# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Atomic text writes: no torn files, no followed temp symlinks, no leftovers."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from store_harness import SqliteStore

from dataprune.core.file_output import (
    overwritten_file,
    store_file_entries,
    write_text_atomically,
)
from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    FunnelStage,
    Verdict,
)
from dataprune.core.runs import RunRecord


def _write_atomically(*args, **kwargs):
    """The byte-oriented writer, imported lazily so this file runs on older trees."""
    from dataprune.core.file_output import write_atomically

    return write_atomically(*args, **kwargs)


def _same_target(*args, **kwargs):
    """The target comparison, imported lazily so this file runs on older trees."""
    from dataprune.core.file_output import same_target

    return same_target(*args, **kwargs)


def _protected_content(path: str) -> str | None:
    """The content sniff, imported lazily so this file runs on older trees."""
    from dataprune.core.file_output import protected_content

    return protected_content(path)


def test_write_creates_parent_directories_and_exact_text(tmp_path: Path) -> None:
    """A nested target gets its directories and the exact text."""
    target = tmp_path / "a" / "b" / "report.md"
    write_text_atomically(target, "line one\nline two\n")
    assert target.read_text(encoding="utf-8") == "line one\nline two\n"
    assert not list(target.parent.glob(".*.tmp"))


def test_planted_temp_symlink_is_never_followed(tmp_path: Path) -> None:
    """A symlink planted under a guessable temp name is never written through.

    The temp name carries a random part and is created
    exclusively, so a link planted at the old predictable
    `.<name>.<pid>.tmp` path stays untouched and its target
    keeps its bytes.
    """
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me\n", encoding="utf-8")
    planted = tmp_path / f".export.jsonl.{os.getpid()}.tmp"
    planted.symlink_to(victim)
    target = tmp_path / "export.jsonl"
    write_text_atomically(target, '{"run": 1}\n')
    assert victim.read_text(encoding="utf-8") == "keep me\n"
    assert target.read_text(encoding="utf-8") == '{"run": 1}\n'
    assert not target.is_symlink()
    leftovers = [p for p in tmp_path.glob(".*.tmp") if p != planted]
    assert leftovers == []


def test_failed_write_leaves_target_and_no_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure mid-write keeps the old target bytes and removes the temp file."""
    target = tmp_path / "export.jsonl"
    target.write_text("previous\n", encoding="utf-8")

    def failing_fsync(fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", failing_fsync)
    with pytest.raises(OSError):
        write_text_atomically(target, "replacement\n")
    assert target.read_text(encoding="utf-8") == "previous\n"
    assert not list(tmp_path.glob(".*.tmp"))


def test_existing_target_keeps_its_mode(tmp_path: Path) -> None:
    """Replacing an existing file keeps the permissions it already has."""
    target = tmp_path / "export.jsonl"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o640)
    write_text_atomically(target, "new\n")
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert target.read_text(encoding="utf-8") == "new\n"


def test_new_file_gets_umask_derived_mode(tmp_path: Path) -> None:
    """A new file gets the mode an ordinary create gives it under the umask."""
    previous = os.umask(0o027)
    try:
        target = tmp_path / "export.jsonl"
        write_text_atomically(target, "new\n")
    finally:
        os.umask(previous)
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_symlink_at_final_path_is_replaced_never_followed(tmp_path: Path) -> None:
    """A symlink at the final path is replaced; its target keeps its bytes."""
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me\n", encoding="utf-8")
    victim.chmod(0o600)
    link = tmp_path / "report.md"
    link.symlink_to(victim)
    previous = os.umask(0o027)
    try:
        write_text_atomically(link, "new\n")
    finally:
        os.umask(previous)
    assert victim.read_text(encoding="utf-8") == "keep me\n"
    assert not link.is_symlink()
    assert link.read_text(encoding="utf-8") == "new\n"
    # The replacement is a new file: umask mode, not the victim's mode.
    assert stat.S_IMODE(link.stat().st_mode) == 0o640


def test_dangling_symlink_creates_nothing_at_its_target(tmp_path: Path) -> None:
    """A dangling link is replaced; nothing appears at the path it names."""
    target = tmp_path / "elsewhere" / "created.txt"
    link = tmp_path / "export.jsonl"
    link.symlink_to(target)
    write_text_atomically(link, "new\n")
    assert not target.exists()
    assert not (tmp_path / "elsewhere").exists()
    assert not link.is_symlink()
    assert link.read_text(encoding="utf-8") == "new\n"


def test_symlink_to_fifo_is_replaced_without_opening_it(tmp_path: Path) -> None:
    """A link to a FIFO is replaced, never opened: the write does not block."""
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    link = tmp_path / "report.md"
    link.symlink_to(fifo)
    done: list[bool] = []

    def write() -> None:
        write_text_atomically(link, "new\n")
        done.append(True)

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    writer.join(timeout=10)
    assert not writer.is_alive()
    assert done == [True]
    assert stat.S_ISFIFO(fifo.stat().st_mode)
    assert not link.is_symlink()
    assert link.read_text(encoding="utf-8") == "new\n"


@pytest.mark.requires_nonroot
def test_unwritable_directory_with_symlink_raises_and_spares_target(tmp_path: Path) -> None:
    """No temp file and a link at the path: raise, never write through."""
    victim_dir = tmp_path / "elsewhere"
    victim_dir.mkdir()
    victim = victim_dir / "victim.txt"
    victim.write_text("keep me\n", encoding="utf-8")
    link_dir = tmp_path / "shared"
    link_dir.mkdir()
    link = link_dir / "export.jsonl"
    link.symlink_to(victim)
    link_dir.chmod(0o555)
    try:
        with pytest.raises(PermissionError):
            write_text_atomically(link, "new\n")
    finally:
        link_dir.chmod(0o755)
    assert victim.read_text(encoding="utf-8") == "keep me\n"
    assert link.is_symlink()


@pytest.mark.requires_nonroot
def test_unwritable_directory_writes_existing_file_directly(tmp_path: Path) -> None:
    """An unwritable directory still updates a writable existing target.

    No temp file can be created there, so the existing regular
    file is written directly, as a plain write does.
    """
    target = tmp_path / "export.jsonl"
    target.write_text("old\n", encoding="utf-8")
    inode = target.stat().st_ino
    tmp_path.chmod(0o555)
    try:
        write_text_atomically(target, "new\n", allow_in_place=True)
    finally:
        tmp_path.chmod(0o755)
    assert target.read_text(encoding="utf-8") == "new\n"
    # The direct write keeps the same file, so its mode stands too.
    assert target.stat().st_ino == inode


def test_symlink_to_directory_refuses_as_directory(tmp_path: Path) -> None:
    """A link naming a directory refuses as a directory; nothing changes."""
    directory = tmp_path / "outdir"
    directory.mkdir()
    link = tmp_path / "export.jsonl"
    link.symlink_to(directory, target_is_directory=True)
    with pytest.raises(IsADirectoryError):
        write_text_atomically(link, "new\n")
    assert link.is_symlink()
    assert list(directory.iterdir()) == []
    assert not list(tmp_path.glob(".*.tmp"))


def test_directory_target_fails_without_temp_file(tmp_path: Path) -> None:
    """Naming an existing directory fails and leaves no temp file behind."""
    target = tmp_path / "adir"
    target.mkdir()
    with pytest.raises(OSError):
        write_text_atomically(target, "new\n")
    assert not list(tmp_path.glob(".*.tmp"))


def test_fifo_target_receives_text_without_temp_file(tmp_path: Path) -> None:
    """A FIFO target is written directly: its reader gets the exact text."""
    fifo = tmp_path / "report.md"
    os.mkfifo(fifo)
    received: list[bytes] = []

    def drain() -> None:
        fd = os.open(fifo, os.O_RDONLY)
        chunks = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        os.close(fd)
        received.append(b"".join(chunks))

    reader = threading.Thread(target=drain)
    reader.start()
    write_text_atomically(fifo, "# report\n")
    reader.join(timeout=10)
    assert not reader.is_alive()
    assert received == [b"# report\n"]
    assert not list(tmp_path.glob(".*.tmp"))


def test_write_text_atomically_returns_a_durable_result(tmp_path: Path) -> None:
    """The text writer delegates and returns its result."""
    target = tmp_path / "report.md"
    result = write_text_atomically(target, "new\n")
    assert result.durable is True
    assert result.warnings == ()
    assert target.read_text(encoding="utf-8") == "new\n"


def test_atomic_write_accepts_bytes(tmp_path: Path) -> None:
    """Bytes land exactly; no encoding step touches them."""
    target = tmp_path / "report.md"
    payload = "héllo —\n".encode()
    result = _write_atomically(target, payload)
    assert result.durable is True
    assert result.warnings == ()
    assert target.read_bytes() == payload


def test_atomic_write_restores_target_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the temp file's group differs, the target's group is restored on it."""
    target = tmp_path / "report.md"
    target.write_text("old\n", encoding="utf-8")
    wanted = target.stat().st_gid
    real_fstat = os.fstat

    def _other_group(fd: int):
        found = real_fstat(fd)
        return os.stat_result(
            (
                found.st_mode,
                found.st_ino,
                found.st_dev,
                found.st_nlink,
                found.st_uid,
                found.st_gid + 1000,
                found.st_size,
                found.st_atime,
                found.st_mtime,
                found.st_ctime,
            )
        )

    calls: list[tuple[int, int]] = []
    real_fchown = os.fchown
    own_thread = threading.get_ident()

    def _record_fchown(fd: int, uid: int, gid: int) -> None:
        # os.fchown is shared by every thread in the worker: record only
        # this test's thread, and pass every other call through for real.
        if threading.get_ident() != own_thread:
            real_fchown(fd, uid, gid)
            return
        calls.append((uid, gid))

    monkeypatch.setattr(os, "fstat", _other_group)
    monkeypatch.setattr(os, "fchown", _record_fchown)
    result = _write_atomically(target, "new\n")
    assert calls == [(-1, wanted)]
    assert result.durable is True
    assert result.warnings == ()
    assert target.read_text(encoding="utf-8") == "new\n"


@pytest.mark.requires_nonroot
def test_atomic_write_keeps_real_secondary_group(tmp_path: Path) -> None:
    """End to end: a target owned by a second group keeps that group.

    Non-root only: under a user namespace's root (``unshare -r``) the
    test user's secondary groups are not mapped, so even the setup
    chown to one of them fails with EINVAL.
    """
    others = [gid for gid in os.getgroups() if gid != os.getegid()]
    if not others:
        pytest.skip("needs a second group for the test user")
    target = tmp_path / "report.md"
    target.write_text("old\n", encoding="utf-8")
    os.chown(target, -1, others[0])
    result = _write_atomically(target, "new\n")
    assert result.durable is True
    assert target.stat().st_gid == others[0]
    assert target.read_text(encoding="utf-8") == "new\n"


def test_atomic_write_group_failure_warns_and_lands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A group restore that permission-fails warns; the write still lands."""
    target = tmp_path / "report.md"
    target.write_text("old\n", encoding="utf-8")
    wanted = target.stat().st_gid
    real_fstat = os.fstat

    def _other_group(fd: int):
        found = real_fstat(fd)
        return os.stat_result(
            (
                found.st_mode,
                found.st_ino,
                found.st_dev,
                found.st_nlink,
                found.st_uid,
                found.st_gid + 1000,
                found.st_size,
                found.st_atime,
                found.st_mtime,
                found.st_ctime,
            )
        )

    def _denied(fd: int, uid: int, gid: int) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "fstat", _other_group)
    monkeypatch.setattr(os, "fchown", _denied)
    result = _write_atomically(target, "new\n")
    assert result.durable is True
    assert len(result.warnings) == 1
    assert result.warnings[0].startswith(f"could not preserve group {wanted} on {target}: ")
    assert "continuing with the temp file's group and mode" in result.warnings[0]
    assert target.read_text(encoding="utf-8") == "new\n"


def test_atomic_write_directory_sync_failure_is_not_durable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed directory sync lands the bytes but reports not durable."""
    target = tmp_path / "report.md"
    target.write_text("old\n", encoding="utf-8")
    real_fsync = os.fsync

    def _fail_directory_sync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, "Input/output error")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _fail_directory_sync)
    result = _write_atomically(target, "new\n")
    assert result.durable is False
    assert len(result.warnings) == 1
    assert result.warnings[0].startswith(f"written to {target}, but not durable: ")
    assert "directory sync failed" in result.warnings[0]
    assert target.read_bytes() == b"new\n"


def test_atomic_write_directory_open_einval_stays_durable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A filesystem that refuses directory opens keeps the durable result."""
    target = tmp_path / "report.md"
    real_open = os.open

    def _open_or_einval(path, flags: int, *args):
        if flags & getattr(os, "O_DIRECTORY", 0):
            raise OSError(errno.EINVAL, "Invalid argument")
        return real_open(path, flags, *args)

    monkeypatch.setattr(os, "open", _open_or_einval)
    result = _write_atomically(target, "new\n")
    assert result.durable is True
    assert result.warnings == ()
    assert target.read_text(encoding="utf-8") == "new\n"


def test_atomic_write_base_exception_removes_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A BaseException mid-write removes the temp file and keeps the target."""
    target = tmp_path / "report.md"
    target.write_text("old\n", encoding="utf-8")

    def _interrupted(fd: int) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "fsync", _interrupted)
    with pytest.raises(KeyboardInterrupt):
        _write_atomically(target, "new\n")
    assert target.read_text(encoding="utf-8") == "old\n"
    assert not list(tmp_path.glob(".*.tmp"))


def test_atomic_write_keeps_setgid_mode(tmp_path: Path) -> None:
    """The mode restore runs after the group restore, keeping setgid."""
    target = tmp_path / "report.md"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o2640)
    result = _write_atomically(target, "new\n")
    assert result.durable is True
    assert stat.S_IMODE(target.stat().st_mode) == 0o2640
    assert target.read_text(encoding="utf-8") == "new\n"


def test_atomic_write_temp_never_wider_than_0600_mid_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While the content lands, the temp replacing a 0600 target stays 0600."""
    target = tmp_path / "report.md"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o600)
    real_fsync = os.fsync
    modes: list[int] = []
    own_thread = threading.get_ident()

    def _stat_then_sync(fd: int) -> None:
        # os.fsync is shared by every thread in the worker: record only
        # this test's thread, and sync every descriptor for real.
        if threading.get_ident() == own_thread and not stat.S_ISDIR(os.fstat(fd).st_mode):
            modes.append(stat.S_IMODE(os.fstat(fd).st_mode))
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _stat_then_sync)
    previous = os.umask(0o022)
    try:
        _write_atomically(target, "new\n")
    finally:
        os.umask(previous)
    assert modes, "no file fsync observed mid-write"
    assert all(mode == 0o600 for mode in modes)
    assert target.read_bytes() == b"new\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_atomic_write_group_failure_masks_mode_to_0600(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A group restore that fails lands group-bits off and says the mode."""
    target = tmp_path / "report.md"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o640)
    wanted = target.stat().st_gid
    real_fstat = os.fstat

    def _other_group(fd: int):
        found = real_fstat(fd)
        return os.stat_result(
            (
                found.st_mode,
                found.st_ino,
                found.st_dev,
                found.st_nlink,
                found.st_uid,
                found.st_gid + 1000,
                found.st_size,
                found.st_atime,
                found.st_mtime,
                found.st_ctime,
            )
        )

    def _denied(fd: int, uid: int, gid: int) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "fstat", _other_group)
    monkeypatch.setattr(os, "fchown", _denied)
    result = _write_atomically(target, "new\n")
    assert result.durable is True
    assert len(result.warnings) == 1
    assert result.warnings[0].startswith(f"could not preserve group {wanted} on {target}: ")
    assert "mode 600" in result.warnings[0]
    assert target.read_bytes() == b"new\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_atomic_write_temp_file_created_mode_600(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The temp file replacing an existing target is created 0600."""
    target = tmp_path / "report.md"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o644)
    real_open = os.open
    modes: dict[str, int] = {}
    own_thread = threading.get_ident()

    def _spy_open(path, flags: int, *args, **kwargs):  # type: ignore[no-untyped-def]
        # os.open is shared by every thread in the worker: record only
        # this test's thread, and open every path for real.
        fd = real_open(path, flags, *args, **kwargs)
        if threading.get_ident() == own_thread and flags & os.O_CREAT and args:
            modes[str(path)] = args[0]
        return fd

    monkeypatch.setattr(os, "open", _spy_open)
    _write_atomically(target, "new\n")
    temps = {
        path: mode for path, mode in modes.items() if Path(path).name.startswith(".report.md.")
    }
    assert len(temps) == 1
    assert list(temps.values())[0] == 0o600


def test_atomic_write_fchmod_eperm_aborts_and_spares_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mode restore that permission-fails aborts; the target is untouched."""
    target = tmp_path / "report.md"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o640)

    def _denied(fd: int, mode: int) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "fchmod", _denied)
    with pytest.raises(PermissionError):
        _write_atomically(target, "new\n")
    assert target.read_bytes() == b"old\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert not list(tmp_path.glob(".*.tmp"))


def test_atomic_write_unsupported_file_fsync_is_not_durable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unsupported temp-file fsync warns once; the bytes still land."""
    target = tmp_path / "report.md"
    target.write_text("old\n", encoding="utf-8")
    real_fsync = os.fsync

    def _unsupported_on_files(fd: int) -> None:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "Invalid argument")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _unsupported_on_files)
    result = _write_atomically(target, "new\n")
    assert result.durable is False
    assert len(result.warnings) == 1
    assert "not durable" in result.warnings[0]
    assert target.read_bytes() == b"new\n"


def test_atomic_write_second_fsync_covers_mode_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fsync after the mode restore guards the metadata too."""
    target = tmp_path / "report.md"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o640)
    real_fsync = os.fsync
    file_syncs: list[int] = []
    own_thread = threading.get_ident()

    def _fail_second_file_sync(fd: int) -> None:
        # os.fsync is shared by every thread in the worker: count only
        # this test's thread, and sync every other descriptor for real.
        if threading.get_ident() != own_thread or stat.S_ISDIR(os.fstat(fd).st_mode):
            real_fsync(fd)
            return
        file_syncs.append(fd)
        if len(file_syncs) == 2:
            raise OSError(errno.EINVAL, "Invalid argument")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _fail_second_file_sync)
    result = _write_atomically(target, "new\n")
    assert len(file_syncs) == 2
    assert result.durable is False
    assert "not durable" in result.warnings[0]
    assert target.read_bytes() == b"new\n"


def test_atomic_write_new_mode_sets_new_file_mode(tmp_path: Path) -> None:
    """A new file takes the caller's new_mode under the umask."""
    target = tmp_path / "report.md"
    previous = os.umask(0o022)
    try:
        result = _write_atomically(target, "new\n", new_mode=0o640)
    finally:
        os.umask(previous)
    assert result.durable is True
    assert result.warnings == ()
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_atomic_write_new_file_keeps_umask_default(tmp_path: Path) -> None:
    """Guard: a new file without new_mode keeps the umask default."""
    target = tmp_path / "report.md"
    previous = os.umask(0o027)
    try:
        result = _write_atomically(target, "new\n")
    finally:
        os.umask(previous)
    assert result.durable is True
    assert result.warnings == ()
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_atomic_write_sweep_stale_temps_removes_only_exact_names(
    tmp_path: Path,
) -> None:
    """The sweep removes exact leftover temp names and keeps near misses."""
    target = tmp_path / "report.md"
    target.write_text("old\n", encoding="utf-8")
    stale_new = tmp_path / f".report.md.{'ab' * 8}.tmp"
    stale_old = tmp_path / f"report.md.tmp.{'cd' * 16}"
    near_misses = [
        f".report.md.{'ab' * 7}.tmp",
        f".report.md.{'ab' * 8}.tmp.bak",
        f"report.md.tmp.{'cd' * 15}",
        f"report.md.tmp.{'cd' * 16}~",
        f"other.md.tmp.{'cd' * 16}",
    ]
    stale_new.write_text("stale", encoding="utf-8")
    stale_old.write_text("stale", encoding="utf-8")
    for name in near_misses:
        (tmp_path / name).write_text("mine", encoding="utf-8")
    result = _write_atomically(target, "new\n", sweep_stale_temps=True)
    assert result.durable is True
    assert not stale_new.exists()
    assert not stale_old.exists()
    for name in near_misses:
        assert (tmp_path / name).read_text(encoding="utf-8") == "mine"
    assert target.read_bytes() == b"new\n"


def test_atomic_write_leaves_stale_temps_without_sweep(tmp_path: Path) -> None:
    """Guard: without the sweep option, leftover temps stay put."""
    target = tmp_path / "report.md"
    target.write_text("old\n", encoding="utf-8")
    stale = tmp_path / f".report.md.{'ab' * 8}.tmp"
    stale.write_text("stale", encoding="utf-8")
    _write_atomically(target, "new\n")
    assert stale.read_text(encoding="utf-8") == "stale"
    assert target.read_bytes() == b"new\n"


def test_atomic_write_interrupted_replace_keeps_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guard: an interrupt at replace keeps the old bytes and no temp."""
    target = tmp_path / "report.md"
    target.write_text("old\n", encoding="utf-8")

    def _interrupted(src, dst, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", _interrupted)
    with pytest.raises(KeyboardInterrupt):
        _write_atomically(target, "new\n")
    assert target.read_text(encoding="utf-8") == "old\n"
    assert not list(tmp_path.glob(".*.tmp"))


def test_store_entries_cover_realpath_siblings(tmp_path: Path) -> None:
    """A symlinked store protects the real file's SQLite siblings too.

    SQLite journals beside the real file, so the spelled
    siblings alone leave the live journal unprotected.
    """
    real = tmp_path / "data" / "store.db"
    real.parent.mkdir()
    real.write_bytes(b"store")
    link = tmp_path / "home" / "dataprune.db"
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(real)
    entries = store_file_entries("the store", str(link))
    paths = [path for _, path in entries]
    for suffix in ("", "-journal", "-wal", "-shm"):
        assert str(link) + suffix in paths
        assert os.path.realpath(str(link)) + suffix in paths
    assert overwritten_file(str(real) + "-journal", entries) == "the store"
    assert overwritten_file(str(real) + "-wal", entries) == "the store"
    assert overwritten_file(str(real) + "-shm", entries) == "the store"


def test_store_entries_cover_symlinked_parent(tmp_path: Path) -> None:
    """A store under a symlinked directory protects the real siblings."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "store.db").write_bytes(b"store")
    (tmp_path / "alias").symlink_to(data, target_is_directory=True)
    entries = store_file_entries("the store", str(tmp_path / "alias" / "store.db"))
    assert overwritten_file(str(data / "store.db-journal"), entries) == "the store"
    assert overwritten_file(str(data / "store.db"), entries) == "the store"


def test_store_entries_deduplicate_without_symlink(tmp_path: Path) -> None:
    """Without a symlink, the entries are the four spelled siblings."""
    entries = store_file_entries("the store", str(tmp_path / "store.db"))
    assert entries == [
        ("the store", str(tmp_path / "store.db") + suffix)
        for suffix in ("", "-journal", "-wal", "-shm")
    ]


def test_same_target_equal_path(tmp_path: Path) -> None:
    """A path is its own write target."""
    target = tmp_path / "store.db-journal"
    target.write_bytes(b"journal")
    assert _same_target(str(target), str(target)) is True


def test_same_target_symlinked_file(tmp_path: Path) -> None:
    """A symlink and its target are one write target."""
    real = tmp_path / "store.db-journal"
    real.write_bytes(b"journal")
    link = tmp_path / "link-journal"
    link.symlink_to(real)
    assert _same_target(str(link), str(real)) is True


def test_same_target_symlinked_directory(tmp_path: Path) -> None:
    """One file reached through a symlinked directory is one target."""
    data = tmp_path / "data"
    data.mkdir()
    (tmp_path / "alias").symlink_to(data, target_is_directory=True)
    assert (
        _same_target(
            str(tmp_path / "alias" / "store.db-journal"),
            str(data / "store.db-journal"),
        )
        is True
    )


def test_same_target_hard_link(tmp_path: Path) -> None:
    """A hard link and its sibling are one write target."""
    first = tmp_path / "first.db-journal"
    first.write_bytes(b"journal")
    second = tmp_path / "second.db-journal"
    os.link(first, second)
    assert _same_target(str(first), str(second)) is True


def test_same_target_different_basenames(tmp_path: Path) -> None:
    """Different basenames in one directory are different targets."""
    first = tmp_path / "store.db-journal"
    first.write_bytes(b"journal")
    second = tmp_path / "store.db-wal"
    second.write_bytes(b"wal")
    assert _same_target(str(first), str(second)) is False


def test_same_target_missing_parent(tmp_path: Path) -> None:
    """An unstatable parent directory means no match, never an error."""
    assert (
        _same_target(
            str(tmp_path / "gone-a" / "store.db-journal"),
            str(tmp_path / "gone-b" / "store.db-journal"),
        )
        is False
    )


def test_overwritten_file_sees_shared_directory_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two spellings whose parents share (st_dev, st_ino) are one target.

    Deterministic stand-in for a bind mount: the stat lookup is
    stubbed so two different directories report one identity.
    """
    dir_a = tmp_path / "a"
    dir_a.mkdir()
    dir_b = tmp_path / "b"
    dir_b.mkdir()
    real_stat = os.stat

    def fake_stat(path, *args, **kwargs):
        if os.path.realpath(path) in (os.path.realpath(dir_a), os.path.realpath(dir_b)):
            return SimpleNamespace(st_dev=7, st_ino=7)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", fake_stat)
    entries = store_file_entries("the store", str(dir_a / "store.db"))
    assert overwritten_file(str(dir_b / "store.db-journal"), entries) == "the store"


def _seed_bind_store(path: Path) -> None:
    """One exportable run, so the export under test would write on a miss."""
    card = EvidenceCard(
        column=ColumnMetadata(
            name="a", table="t", query_count=0, created_date="2020-01-01", data_type="VARCHAR"
        ),
        verdict=Verdict.PRUNE,
        checks=[],
    )
    record = RunRecord(
        run_id="run1",
        recorded_at="2025-01-01T00:00:00+00:00",
        table="t",
        adapter="duckdb",
        evidence_cards=[card],
        funnel_stages=[FunnelStage(name="discovered", count=1, columns=[])],
        funnel={"discovered": 1},
        prunable=["a"],
        total_columns=1,
    )
    store = SqliteStore(path)
    try:
        store.record(record)
    finally:
        store.close()


_BIND_PROBE_SOURCE = """\
import os
import subprocess
import sys

sys.path.insert(0, @@SRC@@)
from dataprune.core.file_output import overwritten_file, store_file_entries

real_store = @@REAL@@
target = @@TARGET@@
failures = []
if os.path.exists(target):
    failures.append("journal pre-exists at " + target)
entries = store_file_entries("the store", real_store)
label = overwritten_file(target, entries)
if label != "the store":
    failures.append("check missed: %r" % (label,))
export = subprocess.run(
    [sys.executable, "-m", "dataprune", "runs", "export",
     "--store", real_store, "--output", target],
    capture_output=True, text=True, check=False, timeout=120,
)
if export.returncode != 1:
    failures.append(
        "export exit %r out=%r err=%r" % (export.returncode, export.stdout, export.stderr)
    )
if "would overwrite the store" not in export.stderr:
    failures.append("wrong refusal: %r" % (export.stderr,))
if os.path.exists(target):
    failures.append("export wrote the journal")
if failures:
    raise SystemExit("; ".join(failures))
"""


def test_overwritten_file_sees_bind_mounted_journal(tmp_path: Path) -> None:
    """A bind-mounted store dir: the journal under the mount still matches.

    The check runs in a child user-plus-mount namespace where the
    store directory is bind-mounted at a second path, with no
    journal present; realpath cannot see the mount, so only the
    directory-identity rule matches.
    """
    unshare = shutil.which("unshare")
    if unshare is None:
        pytest.skip("unshare unavailable: cannot mount a bind namespace")
    realdir = tmp_path / "real"
    realdir.mkdir()
    mntdir = tmp_path / "mnt"
    mntdir.mkdir()
    real_store = realdir / "store.db"
    _seed_bind_store(real_store)
    mount_line = " ".join(["mount", "--bind", shlex.quote(str(realdir)), shlex.quote(str(mntdir))])
    capability = subprocess.run(
        [
            unshare,
            "-rm",
            "sh",
            "-c",
            f"{mount_line} && test -f {shlex.quote(str(mntdir / 'store.db'))}",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if capability.returncode != 0:
        pytest.skip(
            f"unshare mount refused (exit {capability.returncode}): {capability.stderr.strip()}"
        )
    probe = tmp_path / "probe_bind.py"
    probe.write_text(
        _BIND_PROBE_SOURCE.replace(
            "@@SRC@@", repr(str(Path(__file__).resolve().parents[2] / "src"))
        )
        .replace("@@REAL@@", repr(str(real_store)))
        .replace("@@TARGET@@", repr(str(mntdir / "store.db-journal"))),
        encoding="utf-8",
    )
    child = subprocess.run(
        [
            unshare,
            "-rm",
            "sh",
            "-c",
            f"{mount_line} && exec {shlex.quote(sys.executable)} {shlex.quote(str(probe))}",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert child.returncode == 0, child.stdout + child.stderr


def test_protected_content_refuses_sqlite_header(tmp_path: Path) -> None:
    """A file starting with the SQLite header is a database, whatever its name."""
    target = tmp_path / "copy.db"
    target.write_bytes(b"SQLite format 3\x00" + b"\x00" * 100)
    assert _protected_content(str(target)) == "a SQLite database (a DataPrune store or its copy)"


def test_protected_content_ignores_json_without_marker(tmp_path: Path) -> None:
    """A JSON object stays replaceable."""
    target = tmp_path / "report.json"
    target.write_bytes(b'{"columns": []}')
    assert _protected_content(str(target)) is None


def test_protected_content_ignores_large_json(tmp_path: Path) -> None:
    """A JSON file larger than the prefix stays replaceable."""
    target = tmp_path / "big.json"
    padding = b"x" * (1024 * 1024)
    target.write_bytes(b'{"__format__": 2, "pad": "' + padding + b'"}')
    assert _protected_content(str(target)) is None


def test_protected_content_ignores_fifo_without_blocking(tmp_path: Path) -> None:
    """A FIFO is not a regular file, so the sniff returns None at once."""
    target = tmp_path / "pipe"
    os.mkfifo(target)
    assert _protected_content(str(target)) is None


def test_protected_content_ignores_missing_file(tmp_path: Path) -> None:
    """A missing path sniffs as nothing, so the list alone decides."""
    assert _protected_content(str(tmp_path / "missing.json")) is None


def test_protected_content_ignores_lock_without_tag_sibling(tmp_path: Path) -> None:
    """A `.lock` with no sibling sniffs as nothing."""
    lock = tmp_path / "lonely.lock"
    lock.write_bytes(b"")
    assert _protected_content(str(lock)) is None


def test_protected_content_ignores_reports_and_text(tmp_path: Path) -> None:
    """Markdown, JSONL, text and empty files stay replaceable."""
    markdown = tmp_path / "report.md"
    markdown.write_bytes(b"# DataPrune report\n")
    assert _protected_content(str(markdown)) is None
    export = tmp_path / "out.jsonl"
    export.write_bytes(b'{"run_id": "a"}\n{"run_id": "b"}\n')
    assert _protected_content(str(export)) is None
    text = tmp_path / "notes.txt"
    text.write_bytes(b"plain text\n")
    assert _protected_content(str(text)) is None
    empty = tmp_path / "empty.json"
    empty.write_bytes(b"")
    assert _protected_content(str(empty)) is None


def test_protected_content_refuses_rollback_journal(tmp_path: Path) -> None:
    """A file starting with the journal magic is a rollback journal."""
    target = tmp_path / "store.db-journal"
    target.write_bytes(bytes.fromhex("d9d505f920a163d7") + b"\x00" * 100)
    assert _protected_content(str(target)) == "a SQLite rollback journal"


def test_protected_content_refuses_write_ahead_log(tmp_path: Path) -> None:
    """A file starting with either WAL magic is a write-ahead log."""
    for magic in ("377f0682", "377f0683"):
        target = tmp_path / f"store-{magic}.db-wal"
        target.write_bytes(bytes.fromhex(magic) + b"\x00" * 100)
        assert _protected_content(str(target)) == "a SQLite write-ahead log"


def test_protected_content_ignores_format1_lookalikes(tmp_path: Path) -> None:
    """Single-object exports, JSON reports and lists of numbers stay replaceable."""
    single = tmp_path / "single.json"
    single.write_bytes(
        json.dumps(
            {
                "adapter": "duckdb",
                "table": "t",
                "run_id": "r",
                "total_columns": 5,
                "prunable": ["a", "b"],
                "needs_review": [],
            },
            sort_keys=True,
        ).encode("utf-8")
    )
    assert _protected_content(str(single)) is None
    report = tmp_path / "report.json"
    report.write_bytes(
        json.dumps(
            {"table": "t", "columns": [{"name": "a"}], "counts": {"prunable": 1}},
            sort_keys=True,
        ).encode("utf-8")
    )
    assert _protected_content(str(report)) is None
    numbers = tmp_path / "numbers.json"
    numbers.write_bytes(json.dumps({"a": [1, 2, 3], "b.c": [4]}, sort_keys=True).encode("utf-8"))
    assert _protected_content(str(numbers)) is None


def test_protected_content_ignores_large_jsonl_export(tmp_path: Path) -> None:
    """A JSONL export past the first megabyte stays replaceable."""
    target = tmp_path / "previous.jsonl"
    line = (
        json.dumps(
            {"adapter": "duckdb", "table": "t", "run_id": "r" * 60, "total_columns": 500},
            sort_keys=True,
        )
        + "\n"
    )
    raw = (line * 9000).encode("utf-8")
    assert len(raw) > 1024 * 1024
    target.write_bytes(raw)
    assert _protected_content(str(target)) is None


def test_protected_content_never_opens_devices_fifos_or_empty(tmp_path: Path, monkeypatch) -> None:
    """Devices, FIFOs and empty files are ruled out before any open."""
    opened: list[str] = []
    real_open = os.open
    own_thread = threading.get_ident()

    def _spy(path, *args, **kwargs):
        # os.open is shared by every thread in the worker: record only
        # this test's thread, and open every path for real.
        if threading.get_ident() == own_thread:
            opened.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", _spy)
    assert _protected_content("/dev/null") is None
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    assert _protected_content(str(fifo)) is None
    empty = tmp_path / "empty.json"
    empty.write_bytes(b"")
    assert _protected_content(str(empty)) is None
    watched = ("/dev/null", str(fifo), str(empty))
    assert [path for path in opened if path in watched] == []


@pytest.mark.parametrize(
    ("spelling", "descriptor"),
    [
        ("/dev//stdout", 1),
        ("//dev/stdout", 1),
        ("/dev/./stdout", 1),
        ("/dev/stderr/.", 2),
        ("/dev//fd//3", 3),
        ("/proc/self//fd/4", 4),
        ("/dev/fd/../stdout", None),
        ("dev/stdout", None),
        ("/dev/stdout/", None),
    ],
)
def test_stream_spellings_ignore_repeated_slashes_and_dots(spelling, descriptor) -> None:
    """A stream spelling is recognised however its slashes and `.` segments are written."""
    from dataprune.core.file_output import stream_output_descriptor

    assert stream_output_descriptor(spelling) == descriptor


def _fake_system_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    """Stand-ins for the device directory, a kernel tree and /dev/shm.

    A test never touches the real ones. Only the stand-in
    directories match: the file system they sit on also holds
    the test's own files, so the whole-file-system match the real
    system file systems get stays off here.
    """
    import dataprune.core.file_output as file_output

    devices = tmp_path / "dev"
    devices.mkdir()
    kernel = tmp_path / "sys"
    kernel.mkdir()
    shared_memory = devices / "shm"
    shared_memory.mkdir()
    monkeypatch.setattr(file_output, "_DEVICE_DIRECTORY", str(devices))
    monkeypatch.setattr(file_output, "_KERNEL_TREES", (str(kernel),))
    if hasattr(file_output, "_ORDINARY_DIRECTORIES"):
        monkeypatch.setattr(file_output, "_ORDINARY_DIRECTORIES", (str(shared_memory),))
    if hasattr(file_output, "_system_filesystems"):
        monkeypatch.setattr(file_output, "_system_filesystems", set)
    if hasattr(file_output, "_system_identities"):
        identities = {(info.st_dev, info.st_ino) for info in (os.stat(devices), os.stat(kernel))}
        monkeypatch.setattr(file_output, "_system_identities", lambda: (identities, set()))
    return devices, kernel, shared_memory


def _fake_device_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in for the device directory (see `_fake_system_tree`)."""
    devices, _kernel, shared_memory = _fake_system_tree(tmp_path, monkeypatch)
    shared_memory.rmdir()
    return devices


def test_write_refuses_to_replace_a_device_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A device alias (a link the system owns) refuses instead of being replaced."""
    devices = _fake_device_directory(tmp_path, monkeypatch)
    alias = devices / "stdin"
    alias.symlink_to("/proc/self/fd/0")
    with pytest.raises(PermissionError, match="system directory"):
        _write_atomically(alias, b"export\n")
    assert alias.is_symlink()
    assert os.readlink(alias) == "/proc/self/fd/0"
    assert sorted(p.name for p in devices.iterdir()) == ["stdin"]


def test_write_refuses_to_create_a_file_among_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing name in the device directory refuses; nothing is created there."""
    devices = _fake_device_directory(tmp_path, monkeypatch)
    with pytest.raises(PermissionError, match="system directory"):
        _write_atomically(devices / "export.jsonl", b"export\n")
    assert list(devices.iterdir()) == []


def test_write_refuses_inside_a_kernel_tree() -> None:
    """Nothing is ever created inside /proc."""
    with pytest.raises(PermissionError, match="system directory"):
        _write_atomically(Path("/proc/self/dataprune-export.jsonl"), b"export\n")


@pytest.mark.skipif(not Path("/dev/null").exists(), reason="needs /dev/null")
def test_existing_device_node_is_still_written_directly() -> None:
    """An existing device node in the device directory still takes the direct write."""
    result = _write_atomically(Path("/dev/null"), b"discarded\n")
    assert result.durable
    assert stat.S_ISCHR(os.stat("/dev/null").st_mode)


def test_write_refuses_a_missing_subdirectory_among_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing subdirectory of the device directory is judged by its nearest ancestor."""
    devices = _fake_device_directory(tmp_path, monkeypatch)
    with pytest.raises(PermissionError, match="system directory"):
        _write_atomically(devices / "newdir" / "export.json", b"export\n")
    assert not (devices / "newdir").exists()


def test_write_refuses_the_device_directory_under_another_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The device directory reached under another name (a bind mount, a link) still refuses."""
    devices = _fake_device_directory(tmp_path, monkeypatch)
    other_name = tmp_path / "mounted-devices"
    other_name.symlink_to(devices, target_is_directory=True)
    with pytest.raises(PermissionError, match="system directory"):
        _write_atomically(other_name / "export.json", b"export\n")
    assert list(devices.iterdir()) == []


def test_stream_write_refuses_a_read_only_descriptor(tmp_path: Path) -> None:
    """A stream spelling naming a read-only descriptor refuses; the file it reads is untouched."""
    source = tmp_path / "input.txt"
    source.write_bytes(b"precious input\n")
    fd = os.open(source, os.O_RDONLY)
    try:
        with pytest.raises(OSError) as raised:
            _write_atomically(f"/dev/fd/{fd}", b"report\n")
        assert raised.value.errno == errno.EBADF
    finally:
        os.close(fd)
    assert source.read_bytes() == b"precious input\n"


def test_stream_write_keeps_an_appended_file(tmp_path: Path) -> None:
    """A stream spelling naming an appending descriptor adds to the file, never truncates it."""
    log = tmp_path / "log.txt"
    log.write_bytes(b"earlier line\n")
    fd = os.open(log, os.O_WRONLY | os.O_APPEND)
    try:
        _write_atomically(f"/dev/fd/{fd}", b"report\n")
    finally:
        os.close(fd)
    assert log.read_bytes() == b"earlier line\nreport\n"


def test_output_resolution_refuses_a_link_to_a_stream_alias(tmp_path: Path) -> None:
    """A user's link to /dev/stdin refuses instead of resolving to the redirected file."""
    from dataprune.core.file_output import resolve_output_path

    link = tmp_path / "report.md"
    link.symlink_to("/dev/stdin")
    with pytest.raises(PermissionError, match="stream alias"):
        resolve_output_path(str(link))


def test_output_resolution_refuses_a_link_into_the_device_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A link chain with a hop in the device directory refuses before it resolves."""
    from dataprune.core.file_output import resolve_output_path

    devices = _fake_device_directory(tmp_path, monkeypatch)
    (devices / "node").write_bytes(b"")
    hop = tmp_path / "hop"
    hop.symlink_to(devices / "node")
    link = tmp_path / "report.md"
    link.symlink_to(hop)
    with pytest.raises(PermissionError, match="system directory"):
        resolve_output_path(str(link))


def test_output_resolution_keeps_streams_and_links_as_given(tmp_path: Path) -> None:
    """A stream spelling stays as given; an ordinary link is not followed, so the writer replaces it."""
    from dataprune.core.file_output import resolve_output_path

    assert resolve_output_path("/dev//stdout") == Path("/dev//stdout")
    target = tmp_path / "real.md"
    target.write_text("kept\n", encoding="utf-8")
    link = tmp_path / "report.md"
    link.symlink_to(target)
    assert resolve_output_path(str(link)) == link


@pytest.mark.parametrize(
    "nested",
    [
        ("sys", "fs/cgroup"),
        ("sys", "kernel/tracing"),
        ("dev", "pts"),
        ("dev", "mqueue"),
    ],
)
def test_write_refuses_inside_a_file_system_mounted_below_a_system_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nested: tuple[str, str]
) -> None:
    """A tree mounted below a system directory refuses like the directory itself."""
    devices, kernel, _shared_memory = _fake_system_tree(tmp_path, monkeypatch)
    root = kernel if nested[0] == "sys" else devices
    mounted = root / nested[1]
    mounted.mkdir(parents=True)
    existing = mounted / "trace"
    existing.write_bytes(b"kernel state\n")
    with pytest.raises(PermissionError, match="system directory"):
        _write_atomically(existing, b"export\n")
    assert existing.read_bytes() == b"kernel state\n"
    with pytest.raises(PermissionError, match="system directory"):
        _write_atomically(mounted / "new.json", b"export\n")
    assert not (mounted / "new.json").exists()


def test_write_lands_in_the_shared_memory_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ordinary-file directory under the devices still takes writes."""
    _devices, _kernel, shared_memory = _fake_system_tree(tmp_path, monkeypatch)
    _write_atomically(shared_memory / "export.json", b"export\n")
    assert (shared_memory / "export.json").read_bytes() == b"export\n"


@pytest.mark.parametrize(
    "directory",
    ["/sys/fs/cgroup", "/sys/kernel/tracing", "/dev/pts", "/dev/mqueue", "/dev/hugepages"],
)
def test_write_refuses_real_file_systems_below_system_directories(directory: str) -> None:
    """On this host, a name in a tree mounted below /sys or /dev refuses before any write."""
    if not os.path.isdir(directory):
        pytest.skip(f"{directory} is not present")
    with pytest.raises(PermissionError, match="system directory"):
        _write_atomically(Path(directory) / "dataprune-never-written.json", b"export\n")


@pytest.mark.skipif(not os.access("/dev/shm", os.W_OK), reason="needs a writable /dev/shm")
def test_write_lands_in_the_real_shared_memory_directory(tmp_path: Path) -> None:
    """/dev/shm holds ordinary files: a write there lands."""
    target = Path("/dev/shm") / f"dataprune-{tmp_path.name}.json"
    try:
        _write_atomically(target, b"export\n")
        assert target.read_bytes() == b"export\n"
    finally:
        with contextlib.suppress(FileNotFoundError):
            target.unlink()


def _device_stat(mode: int, rdev: int) -> os.stat_result:
    """A stand-in stat result for a device node, never touching a real one."""
    return os.stat_result((mode | 0o600, 1, 1, 1, 0, 0, 0, 0, 0, 0), {"st_rdev": rdev})


@pytest.mark.parametrize(
    ("mode", "rdev", "refusal"),
    [
        (stat.S_IFBLK, os.makedev(8, 0), "block device"),
        (stat.S_IFCHR, os.makedev(1, 1), "character device"),
        (stat.S_IFCHR, os.makedev(1, 4), "character device"),
        (stat.S_IFCHR, os.makedev(1, 11), "character device"),
        (stat.S_IFCHR, os.makedev(10, 130), "character device"),
        (stat.S_IFIFO, 0, None),
        (stat.S_IFSOCK, 0, None),
    ],
    ids=["disk", "mem", "port", "kmsg", "watchdog", "fifo", "socket"],
)
def test_device_classes_decide_the_direct_write(mode: int, rdev: int, refusal: str | None) -> None:
    """Disks and devices that act on writes refuse; streams write directly."""
    from dataprune.core.file_output import _device_refusal

    result = _device_refusal(_device_stat(mode, rdev))
    if refusal is None:
        assert result is None
    else:
        assert result is not None and refusal in result


@pytest.mark.parametrize("name", ["/dev/null", "/dev/zero", "/dev/full"])
def test_harmless_character_devices_write_directly(name: str) -> None:
    """/dev/null, /dev/zero and /dev/full are matched by their device numbers."""
    from dataprune.core.file_output import _device_refusal

    if not Path(name).exists():
        pytest.skip(f"{name} is not present")
    info = os.stat(name)
    assert _device_refusal(_device_stat(stat.S_IFCHR, info.st_rdev)) is None


def test_block_device_refuses_before_it_is_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A block device at the target refuses, naming its class, without being opened."""
    import dataprune.core.file_output as file_output

    disk = tmp_path / "sda"
    disk.write_bytes(b"partition table\n")
    real_lstat = os.lstat

    def fake_lstat(path, *args, **kwargs):
        if os.fspath(path) == str(disk):
            return _device_stat(stat.S_IFBLK, os.makedev(8, 0))
        return real_lstat(path, *args, **kwargs)

    def never_opened(*_args, **_kwargs):
        raise AssertionError("the device was opened")

    monkeypatch.setattr(file_output.os, "lstat", fake_lstat)
    monkeypatch.setattr(file_output, "_write_directly", never_opened)
    with pytest.raises(PermissionError, match="block device"):
        _write_atomically(disk, b"export\n")
    monkeypatch.undo()
    assert disk.read_bytes() == b"partition table\n"


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs /dev/full")
def test_full_device_still_reports_a_full_disk() -> None:
    """/dev/full is written directly and fails as a full disk, as before."""
    with pytest.raises(OSError) as raised:
        _write_atomically(Path("/dev/full"), b"export\n")
    assert raised.value.errno == errno.ENOSPC


def test_output_resolution_leaves_device_nodes_to_the_writer(tmp_path: Path) -> None:
    """/dev/null, named directly or as a link's last hop, is not refused as a system file."""
    from dataprune.core.file_output import resolve_output_path

    if not Path("/dev/null").exists():
        pytest.skip("needs /dev/null")
    assert resolve_output_path("/dev/null") == Path("/dev/null")
    link = tmp_path / "report.md"
    link.symlink_to("/dev/null")
    assert resolve_output_path(str(link)) == Path(os.path.realpath("/dev/null"))


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("4242 (python3) S 1 4242 4242 34816 4242 4194560", os.makedev(136, 0)),
        ("4242 (we ird) x) S 1 4242 4242 34817 4242 4194560", os.makedev(136, 1)),
        ("4242 (daemon) S 1 4242 4242 0 -1 4194560", None),
        ("garbled", None),
    ],
    ids=["pts0", "parens-in-name", "no-terminal", "garbled"],
)
def test_controlling_terminal_number_reads_tty_nr(line: str, expected: int | None) -> None:
    """The controlling terminal's number comes from the stat line's tty_nr field."""
    from dataprune.core.file_output import _terminal_number_from_stat

    assert _terminal_number_from_stat(line) == expected


def test_fifo_in_a_system_directory_refuses_before_it_is_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A FIFO the system owns (an init control FIFO) refuses, naming its class."""
    devices, _kernel, _shared_memory = _fake_system_tree(tmp_path, monkeypatch)
    control = devices / "initctl"
    os.mkfifo(control)
    # A reader keeps an older writer's open from blocking; nothing may arrive.
    reader = os.open(control, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with pytest.raises(PermissionError, match="FIFO or socket in a system directory"):
            _write_atomically(control, b"export\n")
        assert os.read(reader, 64) == b""
    finally:
        os.close(reader)


def test_socket_in_a_system_directory_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A socket the system owns (a log socket) refuses, naming its class."""
    import socket

    devices, _kernel, _shared_memory = _fake_system_tree(tmp_path, monkeypatch)
    # Bind by a relative name: a socket path is limited to about a
    # hundred bytes, which a long temporary directory exceeds.
    monkeypatch.chdir(devices)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        server.bind("log")
        with pytest.raises(PermissionError, match="FIFO or socket in a system directory"):
            _write_atomically(devices / "log", b"export\n")
    finally:
        server.close()


def _record_opens(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Spy on every os.open; returns the opened paths, in order."""
    opened: list[str] = []
    real_open = os.open

    def spy(path, *args, **kwargs):
        opened.append(os.fspath(path) if not isinstance(path, int) else f"fd:{path}")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy)
    return opened


def test_unsearchable_system_directory_refuses_as_a_system_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child of a system directory this user may not search refuses, and nothing opens it."""
    _devices, kernel, _shared_memory = _fake_system_tree(tmp_path, monkeypatch)
    tracing = kernel / "kernel" / "tracing"
    tracing.mkdir(parents=True)
    child = tracing / "trace_marker"
    real_lstat = os.lstat
    real_stat = os.stat

    def inside(path) -> bool:
        return not isinstance(path, int) and os.fspath(path).startswith(str(tracing) + os.sep)

    def fake_lstat(path, *args, **kwargs):
        if inside(path):
            raise PermissionError(errno.EACCES, "Permission denied", os.fspath(path))
        return real_lstat(path, *args, **kwargs)

    def fake_stat(path, *args, **kwargs):
        if inside(path):
            raise PermissionError(errno.EACCES, "Permission denied", os.fspath(path))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", fake_lstat)
    monkeypatch.setattr(os, "stat", fake_stat)
    opened = _record_opens(monkeypatch)
    with pytest.raises(PermissionError, match="system directory"):
        _write_atomically(child, b"export\n")
    assert not any(name.startswith(str(tracing)) for name in opened), opened


@pytest.mark.requires_nonroot
def test_unsearchable_directory_refuses_as_unjudged(tmp_path: Path, monkeypatch) -> None:
    """A path that cannot be classified refuses instead of being opened to find out."""
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        opened = _record_opens(monkeypatch)
        with pytest.raises(PermissionError, match="cannot judge the output path"):
            _write_atomically(locked / "report.md", b"export\n")
        monkeypatch.undo()
        assert str(locked / "report.md") not in opened
    finally:
        locked.chmod(0o700)


def test_a_location_that_cannot_be_judged_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the system-location judgement itself fails, the write refuses."""
    import dataprune.core.file_output as file_output

    def failing(_path):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(file_output, "_in_system_location", failing)
    with pytest.raises(PermissionError, match="cannot judge the output path"):
        _write_atomically(tmp_path / "report.md", b"export\n")
    assert not (tmp_path / "report.md").exists()


def _swap_in_a_fifo_before_the_in_place_write(
    monkeypatch: pytest.MonkeyPatch, target: Path, *, reader: list[int] | None = None
) -> None:
    """Refuse the temp file, swapping a FIFO in at the target first.

    That forces the in-place fallback onto a node raced in after
    the writer classified the target as a regular file. With
    ``reader``, a non-blocking reader is opened on the FIFO and
    its descriptor recorded there.
    """
    import dataprune.core.file_output as file_output

    def refuse_temp(*_args, **_kwargs):
        target.unlink()
        os.mkfifo(target)
        if reader is not None:
            reader.append(os.open(target, os.O_RDONLY | os.O_NONBLOCK))
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(file_output, "_create_temp_file", refuse_temp)


def test_in_place_write_never_waits_on_a_fifo_raced_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A FIFO raced in before the in-place write fails it at once instead of hanging."""
    target = tmp_path / "export.jsonl"
    target.write_bytes(b"old\n")
    _swap_in_a_fifo_before_the_in_place_write(monkeypatch, target)
    outcome: list[BaseException | None] = []

    def write() -> None:
        try:
            _write_atomically(target, b"new\n", allow_in_place=True)
        except BaseException as exc:
            outcome.append(exc)
        else:
            outcome.append(None)

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    writer.join(timeout=30)
    if writer.is_alive():
        # Release a writer stuck waiting for a reader, then fail.
        release = os.open(target, os.O_RDONLY | os.O_NONBLOCK)
        writer.join(timeout=30)
        os.close(release)
        pytest.fail("the in-place write waited for a FIFO reader")
    assert len(outcome) == 1
    raised = outcome[0]
    assert isinstance(raised, OSError) and raised.errno == errno.ENXIO, raised


def test_in_place_write_refuses_a_fifo_raced_in_with_a_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A FIFO raced in with a reader is refused as no longer a regular file; it gets nothing."""
    target = tmp_path / "export.jsonl"
    target.write_bytes(b"old\n")
    reader: list[int] = []
    _swap_in_a_fifo_before_the_in_place_write(monkeypatch, target, reader=reader)
    try:
        with pytest.raises(PermissionError, match="no longer a regular file"):
            _write_atomically(target, b"new\n", allow_in_place=True)
        assert os.read(reader[0], 64) == b""
    finally:
        for fd in reader:
            os.close(fd)


def test_in_place_write_refuses_a_fifo_that_reuses_the_written_inode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In place, a FIFO at the written file's inode number refuses: it is not that file."""
    from dataprune.core.file_output import node_identity

    target = tmp_path / "report.md"
    target.write_bytes(b"# report\n")
    written = node_identity(os.stat(target))
    reader: list[int] = []
    _swap_in_a_fifo_before_the_in_place_write(monkeypatch, target, reader=reader)
    real_fstat = os.fstat

    def fake_fstat(fd, *args, **kwargs):
        info = real_fstat(fd, *args, **kwargs)
        if stat.S_ISFIFO(info.st_mode):
            return os.stat_result((info.st_mode, written[1], written[0], *tuple(info)[3:10]))
        return info

    monkeypatch.setattr(os, "fstat", fake_fstat)
    try:
        with pytest.raises(PermissionError, match="no longer a regular file"):
            _write_atomically(target, b"# report\nnotes\n", allow_in_place=True, expected=written)
        monkeypatch.undo()
        assert os.read(reader[0], 64) == b""
    finally:
        for fd in reader:
            os.close(fd)


@pytest.mark.skipif(not hasattr(os, "O_NOCTTY"), reason="needs O_NOCTTY")
def test_in_place_and_direct_writes_never_take_a_controlling_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The in-place rewrite and the direct write open with O_NOCTTY."""
    import dataprune.core.file_output as file_output

    seen: list[tuple[str, int]] = []
    real_open = os.open

    def spy(path, flags, *args, **kwargs):
        seen.append((os.fspath(path) if not isinstance(path, int) else "", flags))
        return real_open(path, flags, *args, **kwargs)

    report = tmp_path / "report.md"
    report.write_bytes(b"old\n")

    def refuse_temp(*_args, **_kwargs):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(file_output, "_create_temp_file", refuse_temp)
    fifo = tmp_path / "out.fifo"
    os.mkfifo(fifo)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    monkeypatch.setattr(os, "open", spy)
    try:
        _write_atomically(report, b"new\n", allow_in_place=True)
        _write_atomically(fifo, b"streamed\n")
    finally:
        monkeypatch.undo()
        os.close(reader)
    writes = {path: flags for path, flags in seen if flags & os.O_WRONLY}
    assert writes[str(report)] & os.O_NOCTTY
    assert writes[str(fifo)] & os.O_NOCTTY
    assert report.read_bytes() == b"new\n"


def test_atomic_write_directory_fsync_einval_stays_durable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A filesystem that refuses directory fsync keeps the durable result."""
    target = tmp_path / "report.md"
    real_fsync = os.fsync

    def _fsync_or_einval(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "Invalid argument")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _fsync_or_einval)
    result = _write_atomically(target, "new\n")
    assert result.durable is True
    assert result.warnings == ()
    assert target.read_text(encoding="utf-8") == "new\n"


@pytest.mark.requires_nonroot
def test_unwritable_directory_regular_target_refuses_without_in_place(tmp_path: Path) -> None:
    """A regular target in an unwritable directory refuses unless allow_in_place."""
    target = tmp_path / "export.jsonl"
    target.write_text("old\n", encoding="utf-8")
    tmp_path.chmod(0o555)
    try:
        with pytest.raises(PermissionError, match="not writable"):
            write_text_atomically(target, "new\n")
    finally:
        tmp_path.chmod(0o755)
    assert target.read_text(encoding="utf-8") == "old\n"
