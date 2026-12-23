# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Atomic text file writes for command output files.

Runs export lands through here so it does not hand-roll a temp
file: a crash or a full disk never leaves a torn file at the
target path, and neither a temp name nobody can predict nor a
link planted at the final path is ever followed.
"""

from __future__ import annotations

import contextlib
import errno
import os
import re
import secrets
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

_TEMP_ATTEMPTS = 100

_SQLITE_HEADER = b"SQLite format 3\x00"

_SQLITE_JOURNAL_MAGIC = bytes.fromhex("d9d505f920a163d7")

_SQLITE_WAL_MAGICS = (bytes.fromhex("377f0682"), bytes.fromhex("377f0683"))

_CONTENT_PREFIX_LIMIT = 1024 * 1024

#: The device directory itself: its entries (`/dev/stdin`,
#: `/dev/stdout`, `/dev/null`, ...) are aliases and nodes the
#: system owns, never output files. Subdirectories that hold
#: ordinary files (`/dev/shm`) are not covered.
_DEVICE_DIRECTORY = "/dev"

#: Kernel pseudo-filesystems: nothing there is ever an output file.
_KERNEL_TREES = ("/proc", "/sys")

#: Directories inside a system location that hold ordinary files.
_ORDINARY_DIRECTORIES = ("/dev/shm",)


def same_target(a: str, b: str) -> bool:
    """True when two paths name the same write target.

    Three rules, in order: the real paths are equal; both paths
    exist and name the same file, which covers hard links and
    names spelled differently on a case-insensitive file system;
    or the real paths share a basename and their parent
    directories share ``(st_dev, st_ino)`` — a bind mount reaches
    one directory under two paths, which realpath cannot see and
    samefile misses while the file is absent. An ``OSError`` from
    the directory stat means no match. Pure: compares paths only,
    writes nothing.
    """
    real_a = os.path.realpath(a)
    real_b = os.path.realpath(b)
    if real_a == real_b:
        return True
    if os.path.exists(a) and os.path.exists(b) and os.path.samefile(a, b):
        return True
    if os.path.basename(real_a) != os.path.basename(real_b):
        return False
    try:
        stat_a = os.stat(os.path.dirname(real_a))
        stat_b = os.stat(os.path.dirname(real_b))
    except OSError:
        return False
    return (stat_a.st_dev, stat_a.st_ino) == (stat_b.st_dev, stat_b.st_ino)


def overwritten_file(output: str, protected: Iterable[tuple[str, str]]) -> str | None:
    """Label of the first protected file an output would overwrite, or None.

    Pure: compares paths only, writes nothing. A pair matches when
    both paths name the same write target (see :func:`same_target`),
    which covers symlinks, hard links, names spelled differently on
    a case-insensitive file system, and bind mounts. Callers pass
    expanded paths.
    """
    for label, path in protected:
        if same_target(output, path):
            return label
    return None


def sibling_file_entries(label: str, path: str, suffixes: Iterable[str]) -> list[tuple[str, str]]:
    """Protected entries for a file and its suffixed siblings.

    Each suffix applies to the given path and to its real
    path, deduplicated: SQLite (and the keep-alive lock)
    places siblings beside the real file, so a store reached
    through a symlink is protected at the siblings that
    actually matter, including through a symlinked parent.
    """
    names = tuple(suffixes)
    seen: set[str] = set()
    entries: list[tuple[str, str]] = []
    for base in (path, os.path.realpath(path)):
        for suffix in names:
            candidate = base + suffix
            if candidate not in seen:
                seen.add(candidate)
                entries.append((label, candidate))
    return entries


def store_file_entries(label: str, path: str) -> list[tuple[str, str]]:
    """Protected entries for a store file and its SQLite siblings."""
    return sibling_file_entries(label, path, ("", "-journal", "-wal", "-shm"))


def _read_sniff_window(path: str) -> bytes | None:
    """Head of a non-empty regular file.

    None for a missing path, a non-regular or empty file, a path
    swapped between the stat and the open, or any ``OSError``,
    so the list check alone decides. Devices, FIFOs and
    zero-size pseudo-files are never opened: the stat rules
    them out first.
    """
    try:
        first = os.stat(path)
    except OSError:
        return None
    if not stat.S_ISREG(first.st_mode) or first.st_size <= 0:
        return None
    try:
        fd = os.open(
            path,
            os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOCTTY", 0),
        )
    except OSError:
        return None
    try:
        try:
            second = os.fstat(fd)
        except OSError:
            return None
        if not stat.S_ISREG(second.st_mode):
            return None
        if (second.st_dev, second.st_ino) != (first.st_dev, first.st_ino):
            return None
        chunks: list[bytes] = []
        remaining = _CONTENT_PREFIX_LIMIT + 1
        while remaining > 0:
            try:
                chunk = os.read(fd, remaining)
            except OSError:
                return None
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        return data[:_CONTENT_PREFIX_LIMIT]
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)


def _describe_sniffed_content(head: bytes) -> str | None:
    """Description of sniffed bytes, or None when replaceable."""
    if head.startswith(_SQLITE_HEADER):
        return "a SQLite database (a DataPrune store or its copy)"
    if head.startswith(_SQLITE_JOURNAL_MAGIC):
        return "a SQLite rollback journal"
    if head.startswith(_SQLITE_WAL_MAGICS):
        return "a SQLite write-ahead log"
    return None


def protected_content(path: str) -> str | None:
    """Description of what an existing file is, or None when replaceable.

    Pure: reads the head (at most one megabyte); writes nothing.
    A SQLite database, its rollback journal, and its
    write-ahead log are described; a missing path, a non-regular
    or empty file, an unreadable file, and any other content (a
    markdown or JSON report, a runs-export JSONL file, plain
    text) return None.
    """
    head = _read_sniff_window(path)
    if head is not None:
        label = _describe_sniffed_content(head)
        if label is not None:
            return label
    return None


def _canonical_spelling(spelling: str) -> str:
    """An absolute spelling with repeated slashes and `.` segments dropped.

    Lexical only, for recognising a stream spelling such as
    `/dev//stdout`: `..` stays, since resolving it needs the file
    system, and the write itself still uses the path as given.
    """
    if not spelling.startswith("/"):
        return spelling
    parts = [part for part in spelling.split("/") if part not in ("", ".")]
    canonical = "/" + "/".join(parts)
    if spelling.endswith("/") and parts:
        canonical += "/"
    return canonical


def stream_output_descriptor(spelling: str) -> int | None:
    """Open file descriptor an --output spelling names, or None for a path.

    Only these spellings take the stream path, once repeated
    slashes and `.` segments are dropped: `/dev/stdin` (fd 0),
    `/dev/stdout` (fd 1), `/dev/stderr` (fd 2), and `/dev/fd/N`,
    `/proc/self/fd/N` and `/proc/<own pid>/fd/N` with a decimal
    N. A stream is written through the open descriptor, never
    reopened, so a descriptor opened read-only (a redirected
    stdin) refuses and an appended one keeps its earlier bytes.
    Any other symlink keeps the atomic write, which replaces the
    link and never follows it, so a link planted in a shared
    directory never redirects the write into a device; nothing
    is created or replaced in a system location (see
    `write_atomically`).
    """
    canonical = _canonical_spelling(spelling)
    if canonical == "/dev/stdin":
        return 0
    if canonical == "/dev/stdout":
        return 1
    if canonical == "/dev/stderr":
        return 2
    for prefix in ("/dev/fd/", "/proc/self/fd/", f"/proc/{os.getpid()}/fd/"):
        if canonical.startswith(prefix) and re.fullmatch(r"[0-9]+", canonical[len(prefix) :]):
            return int(canonical[len(prefix) :])
    return None


def _system_filesystems() -> set[int]:
    """`st_dev` of each system location that is its own file system.

    The device file system, procfs and sysfs match as a whole, so
    a directory inside one reached from elsewhere (a bind mount of
    a subdirectory) still counts. A location on the root file
    system matches only by identity.
    """
    filesystems: set[int] = set()
    try:
        root_dev = os.stat("/").st_dev
    except OSError:
        root_dev = None
    for location in (_DEVICE_DIRECTORY, *_KERNEL_TREES):
        try:
            info = os.stat(location)
        except OSError:
            continue
        if info.st_dev != root_dev:
            filesystems.add(info.st_dev)
    return filesystems


def _nearest_existing_directory(path: Path) -> Path | None:
    """The nearest ancestor of ``path`` that exists, judged through links."""
    for ancestor in (path.parent, *path.parent.parents):
        if os.path.isdir(ancestor):
            return ancestor
    return None


def _in_system_location(path: Path) -> bool:
    """Whether a path would be created or replaced in a system location.

    Raises ``OSError`` when the judgement itself fails (a stat of
    an ancestor that cannot be completed): callers refuse then,
    never write. An ancestor this user may not search counts as
    unseen, so the walk moves up to one it can see.

    Judged on the spelling as given, before anything resolves,
    from the nearest existing ancestor (so a missing subdirectory
    of the device directory counts). That directory and every
    physical directory above it are compared, as write targets
    (see `same_target`), with the device directory and the
    kernel trees, so a file system mounted below one (cgroup2,
    tracefs, devpts) and a bind mount of one both count; an
    ordinary-file directory inside one (`/dev/shm`) does not.
    """
    ancestor = _nearest_existing_directory(path)
    if ancestor is None:
        return False
    locations = (_DEVICE_DIRECTORY, *_KERNEL_TREES)
    physical = Path(os.path.realpath(ancestor))
    for directory in (physical, *physical.parents):
        name = str(directory)
        if any(same_target(name, ordinary) for ordinary in _ORDINARY_DIRECTORIES):
            return False
        if any(same_target(name, location) for location in locations):
            return True
    return os.stat(ancestor).st_dev in _system_filesystems()


#: Character devices that take output harmlessly: they discard it
#: or report it full. Matched by device number at run time.
_HARMLESS_CHARACTER_DEVICES = ("/dev/null", "/dev/zero", "/dev/full")


def _device_numbers(paths: Iterable[str]) -> set[int]:
    """`st_rdev` of each named device that exists, never opening any."""
    numbers: set[int] = set()
    for name in paths:
        try:
            info = os.stat(name)
        except OSError:
            continue
        if stat.S_ISCHR(info.st_mode):
            numbers.add(info.st_rdev)
    return numbers


def _terminal_number_from_stat(line: str) -> int | None:
    """The controlling terminal's device number in a `/proc/<pid>/stat` line.

    The command name sits in parentheses and may hold spaces or
    parentheses itself, so fields count from the last `)`;
    `tty_nr` is the fifth field after it. None when the process
    has no controlling terminal or the line does not parse.
    """
    _head, _paren, tail = line.rpartition(")")
    fields = tail.split()
    try:
        tty_nr = int(fields[4])
    except (IndexError, ValueError):
        return None
    if tty_nr <= 0:
        return None
    major = (tty_nr >> 8) & 0xFFF
    minor = (tty_nr & 0xFF) | ((tty_nr >> 12) & 0xFFF00)
    return os.makedev(major, minor)


def _controlling_terminal_number() -> int | None:
    """This process's controlling terminal, from `/proc/self/stat` where it exists."""
    try:
        with open("/proc/self/stat", encoding="ascii", errors="replace") as handle:
            line = handle.read()
    except OSError:
        return None
    return _terminal_number_from_stat(line)


def _terminal_device_numbers() -> set[int]:
    """`st_rdev` of this process's own terminals.

    The controlling terminal (`/dev/tty`, and the device it
    stands for where `/proc` names it, so `$(tty)` works with
    every standard stream redirected) and any standard stream
    that is a terminal; judged from descriptors already open, so
    no unknown device is ever opened to find out.
    """
    numbers = _device_numbers(("/dev/tty",))
    controlling = _controlling_terminal_number()
    if controlling is not None:
        numbers.add(controlling)
    for fd in (0, 1, 2):
        try:
            if os.isatty(fd):
                numbers.add(os.fstat(fd).st_rdev)
        except OSError:
            continue
    return numbers


def _device_refusal(info: os.stat_result) -> str | None:
    """Why an existing device must not be written directly, or None.

    A block device (a disk, a partition) always refuses. A
    character device writes only when it is `/dev/null`,
    `/dev/zero` or `/dev/full`, or one of this process's own
    terminals; every other one (`/dev/mem`, `/dev/port`,
    `/dev/kmsg`, a watchdog) refuses before it is opened, since
    an open alone can act on some devices. FIFOs and sockets
    write as streams.
    """
    if stat.S_ISBLK(info.st_mode):
        return "refusing to write to a block device"
    if stat.S_ISCHR(info.st_mode):
        if info.st_rdev in _device_numbers(_HARMLESS_CHARACTER_DEVICES):
            return None
        if info.st_rdev in _terminal_device_numbers():
            return None
        return "refusing to write to a character device that is not a terminal or /dev/null"
    return None


def _cannot_judge(path: Path, exc: OSError) -> PermissionError:
    """The refusal for an output whose location could not be judged."""
    reason = exc.strerror or type(exc).__name__
    return PermissionError(
        errno.EPERM,
        f"cannot judge the output path ({reason}); refusing to write it",
        str(path),
    )


def _refuse_system_location(path: Path) -> None:
    """Raise when a write would create or replace a file in a system location.

    Fails closed: when the location cannot be judged, the write
    refuses as well.
    """
    try:
        inside = _in_system_location(path)
    except OSError as exc:
        raise _cannot_judge(path, exc) from exc
    if inside:
        raise PermissionError(
            errno.EPERM,
            "refusing to create or replace a file in a system directory",
            str(path),
        )


def descriptor_writable(fd: int) -> bool:
    """Whether an open descriptor can take output: open and not read-only."""
    if fcntl is None:  # pragma: no cover - exercised only on non-POSIX
        try:
            os.fstat(fd)
        except OSError:
            return False
        return True
    try:
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    except OSError:
        return False
    return flags & os.O_ACCMODE != os.O_RDONLY


def write_through_descriptor(fd: int, data: bytes) -> None:
    """Write bytes through an already-open descriptor, as the shell wired it.

    The write goes through a duplicate of the descriptor, which
    shares its open file (offset and append mode): nothing is
    opened by name, truncated or replaced, so an appended file
    keeps its earlier bytes. A closed or read-only descriptor
    raises before anything is written. Callers that print to the
    standard streams flush them first, so the bytes keep their
    place after that output.
    """
    if not descriptor_writable(fd):
        raise OSError(errno.EBADF, "the descriptor is closed or not open for writing", fd)
    duplicate = os.dup(fd)
    try:
        handle = os.fdopen(duplicate, "wb")
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(duplicate)
        raise
    with handle as f:
        f.write(data)
        f.flush()


def resolve_output_path(spelling: str) -> Path:
    """The one target an --output spelling writes to, judged before it resolves.

    A stream spelling stays as given: the writer streams through
    its descriptor. Anything else is judged on the spelling as
    given, then on each hop of a final-path link chain, so a
    link that leads through the device directory or a kernel
    tree (`/dev/stdin` reaches a redirected input file through
    `/proc/self/fd/0`) refuses instead of resolving to the file
    at its end. An existing device, FIFO or socket, named
    directly or as the last hop, is left to the writer, which
    judges it by class and location before anything opens it
    (`/dev/null`, this process's terminals and a user's FIFO
    write; a disk or a FIFO the system owns refuses). Any other
    link is never followed: the spelling comes back as given, so
    the no-follow writer replaces the link and the file it
    points to keeps its bytes.

    Raises:
        PermissionError: The spelling, or a link hop, is in a
            system location.
        OSError: The link chain does not end within 40 hops.
    """
    if stream_output_descriptor(spelling) is not None:
        return Path(spelling)
    current = Path(spelling)
    if _is_special_node(current):
        # An existing device, FIFO or socket (`/dev/null`, a
        # terminal) is the writer's to judge, by class and
        # location, before any open.
        return current
    _refuse_system_location(current)
    for _ in range(40):
        try:
            target = os.readlink(current)
        except OSError:
            break
        hop = Path(target) if os.path.isabs(target) else current.parent / target
        if stream_output_descriptor(str(hop)) is not None:
            raise PermissionError(
                errno.EPERM,
                "refusing to resolve an output through a stream alias",
                spelling,
            )
        if _is_special_node(hop):
            return Path(os.path.realpath(spelling))
        _refuse_system_location(hop)
        current = hop
    else:
        raise OSError(errno.ELOOP, "Too many levels of symbolic links", spelling)
    return Path(spelling)


def _is_special_node(path: Path) -> bool:
    """Whether a path names an existing device, FIFO or socket itself, not a link."""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    mode = info.st_mode
    return stat.S_ISCHR(mode) or stat.S_ISBLK(mode) or _is_stream_node(info)


def _is_stream_node(info: os.stat_result) -> bool:
    """Whether a stat result is a FIFO or a socket."""
    return stat.S_ISFIFO(info.st_mode) or stat.S_ISSOCK(info.st_mode)


def _create_temp_file(parent: Path, name: str, *, mode: int) -> tuple[int, Path]:
    """Create a temp file beside the target, exclusively and unpredictably.

    The name carries a random part, so a link planted at a guessed
    name is never the file created; `O_EXCL` retries past any name
    that already exists. The kernel applies the umask to `mode`:
    the caller passes `0o600` when a restore sets the final
    permissions, its new-file mode when the temp lands as created.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    for _ in range(_TEMP_ATTEMPTS):
        tmp = parent / f".{name}.{secrets.token_hex(8)}.tmp"
        try:
            return os.open(tmp, flags, mode), tmp
        except FileExistsError:
            continue
    raise FileExistsError(f"could not create a temporary file in {parent}")


def _open_without_following(target: Path, *, truncate: bool, nonblocking: bool = False) -> int:
    """Open a target for writing without following a final-path link.

    ``nonblocking`` keeps the open from waiting on a FIFO with no
    reader (regular files ignore it), for a caller that expects a
    regular file and must not hang when something else appears.
    A terminal opened here never becomes the controlling one.
    """
    flags = os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NOCTTY", 0)
    if truncate:
        flags |= os.O_TRUNC
    if nonblocking:
        flags |= getattr(os, "O_NONBLOCK", 0)
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    return os.open(target, flags)


NodeIdentity = tuple[int, int, int]
"""A written node as a later append or rewrite checks it: ``(st_dev,
st_ino, file type)``. The type keeps a node of another kind that
reuses the inode number (a FIFO made where the report was) from
ever matching."""


def node_identity(info: os.stat_result) -> NodeIdentity:
    """The identity a stat result describes."""
    return info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode)


def _identity(fd: int) -> NodeIdentity:
    """The identity of an open descriptor's node."""
    return node_identity(os.fstat(fd))


def _write_directly(target: Path, payload: bytes) -> NodeIdentity:
    """Write bytes to a non-regular target (a FIFO, a device) in place.

    No `O_CREAT` and no `O_TRUNC`: the target is written as the
    stream it is, with no temp file and no link followed.

    Returns:
        The identity of the node written.
    """
    fd = _open_without_following(target, truncate=False)
    try:
        handle = os.fdopen(fd, "wb")
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise
    with handle as f:
        written = _identity(f.fileno())
        f.write(payload)
        f.flush()
    return written


def _write_in_place(
    target: Path, payload: bytes, *, expected: NodeIdentity | None = None
) -> NodeIdentity:
    """Rewrite an existing regular file in place; not atomic.

    With ``expected``, the opened file must be that node before
    anything is truncated, so a path swapped for another file
    since refuses with its bytes untouched. The open cannot wait
    on a FIFO raced in after the classification, and whatever it
    lands on must still be a regular file before anything is
    truncated.

    Returns:
        The identity of the file written.
    """
    fd = _open_without_following(target, truncate=False, nonblocking=True)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise PermissionError(
                errno.EPERM,
                "refusing to rewrite a path that is no longer a regular file",
                str(target),
            )
        written = node_identity(info)
        if expected is not None and written != expected:
            raise PermissionError(
                errno.EPERM,
                "refusing to rewrite a report path that changed after it was written",
                str(target),
            )
        os.ftruncate(fd, 0)
        handle = os.fdopen(fd, "wb")
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise
    with handle as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    return written


def open_report_for_append(
    path: Path, written: NodeIdentity | None, *, shown: str | None = None
) -> int:
    """Open a written non-regular report again, to append to it.

    The node at the path is judged before it is opened: it must
    pass the device classes and be the very node the report was
    written to (``written``), so a path swapped for a link or for
    another node after the write refuses instead of receiving the
    appended bytes. The open follows no link, cannot block on a
    FIFO with no reader, never creates the path, and must still
    land on that node.

    Every error names ``shown`` (the path as the user spelled
    it) when given, never the resolved one.

    Raises:
        PermissionError: The node at the path is not the written
            report, or its class refuses writes.
        OSError: The open itself fails.
    """
    name = shown if shown is not None else str(path)
    if written is None:
        raise PermissionError(
            errno.EPERM, "refusing to append to a report whose node was not recorded", name
        )
    # A link at the path is judged by where it leads now; the
    # open below follows nothing, so a link swapped in between
    # refuses there.
    real = Path(os.path.realpath(path))
    try:
        info = os.lstat(real)
    except OSError as exc:
        raise OSError(exc.errno, exc.strerror, name) from exc
    if stat.S_ISLNK(info.st_mode) or node_identity(info) != written:
        raise PermissionError(
            errno.EPERM,
            "refusing to append to a report path that changed after it was written",
            name,
        )
    refusal = _device_refusal(info)
    if refusal is not None:
        raise PermissionError(errno.EPERM, refusal, name)
    flags = (
        os.O_WRONLY
        | os.O_APPEND
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOCTTY", 0)
    )
    try:
        fd = os.open(real, flags)
    except OSError as exc:
        raise OSError(exc.errno, exc.strerror, name) from exc
    try:
        if _identity(fd) != written:
            raise PermissionError(
                errno.EPERM,
                "refusing to append to a report path that changed after it was written",
                name,
            )
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise
    return fd


@dataclass(frozen=True)
class WriteResult:
    """Outcome of one atomic write.

    Args:
        durable: True once the bytes are on disk and the
            directory entry is synced. False when a temp-file
            fsync is unsupported or the post-replace directory
            sync failed: the bytes are in place, but a crash
            could still lose them or the name.
        warnings: User-facing warning lines, without the
            ``Warning: `` prefix. A group restore that
            permission-fails, an unsupported temp-file fsync,
            and a failed directory sync report here; all land
            the bytes. A masked group restore names the mode
            it lands with.
        written: Identity of the node the bytes went to (see
            `NodeIdentity`), or None for a stream written
            through its descriptor. A later append or rewrite
            checks it, so it reaches the same node or nothing.
    """

    durable: bool
    warnings: tuple[str, ...]
    written: NodeIdentity | None = None


_DIRSYNC_SKIP_ERRNOS = frozenset(
    errno_value
    for errno_value in (
        errno.EINVAL,
        errno.ENOTSUP,
        getattr(errno, "EOPNOTSUPP", errno.ENOTSUP),
        errno.EBADF,
    )
)


# fsync failures that mean "this filesystem does not implement fsync here",
# not "the bytes did not reach the disk". Some FUSE, gVisor, virtiofs and 9p
# mounts return these for fsync on a regular file; the write lands without
# the durability barrier and says so, instead of refusing.
_FSYNC_UNSUPPORTED_ERRNOS = frozenset(
    errno_value
    for errno_value in (
        errno.EINVAL,
        getattr(errno, "ENOSYS", errno.EINVAL),
        errno.ENOTSUP,
        getattr(errno, "EOPNOTSUPP", errno.ENOTSUP),
    )
)


def _sync_temp_file(fd: int, target: Path, warnings: list[str]) -> bool:
    """Fsync the temp file; False with a warning when unsupported.

    True means the bytes are confirmed on disk. An "fsync not
    implemented here" errno warns once and reports not durable;
    any other fsync error raises, before the replace.
    """
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in _FSYNC_UNSUPPORTED_ERRNOS:
            raise
        warning = f"written to {target}, but not durable: fsync unsupported ({exc})"
        if warning not in warnings:
            warnings.append(warning)
        return False
    return True


def _current_temp_pattern(name: str) -> re.Pattern[str]:
    """The name `_create_temp_file` gives a temp file for ``name``."""
    return re.compile(r"\." + re.escape(name) + r"\.[0-9a-f]{16}\.tmp")


def is_temp_sibling(path: str, target: Path) -> bool:
    """Whether ``path`` names a temp file the writer makes for ``target``.

    Pure: compares names only. The temp sits beside the target
    and is named after it (see `_create_temp_file`).
    """
    candidate = Path(path)
    return (
        candidate.parent == target.parent
        and _current_temp_pattern(target.name).fullmatch(candidate.name) is not None
    )


def _sweep_stale_temps(parent: Path, name: str) -> None:
    """Remove leftover temp files for a target; best-effort, never raises.

    Only exact leftover names go: the current `.{name}.<16hex>.tmp`
    shape and the previous `{name}.tmp.<32hex>` shape. Near misses,
    another file's temps, and a directory wearing the shape stay.
    The caller holds the lock that makes a matching temp a leftover
    from a crashed run rather than a live writer's file.
    """
    current = _current_temp_pattern(name)
    previous = re.compile(re.escape(name) + r"\.tmp\.[0-9a-f]{32}")
    try:
        entries = list(parent.iterdir())
    except OSError:
        return
    for entry in entries:
        if current.fullmatch(entry.name) or previous.fullmatch(entry.name):
            with contextlib.suppress(OSError):
                entry.unlink()


def _sync_parent_directory(target: Path) -> str | None:
    """Fsync the target's parent directory; a warning line, or None.

    A filesystem that cannot sync directories (or a platform
    without O_DIRECTORY) skips silently and stays durable.
    Any other failure reports a warning; nothing here ever
    raises, since the replace already happened.
    """
    opener = getattr(os, "O_DIRECTORY", None)
    if opener is None:
        return None
    try:
        dir_fd = os.open(target.parent, os.O_RDONLY | opener)
    except OSError as exc:
        if exc.errno in _DIRSYNC_SKIP_ERRNOS:
            return None
        return f"written to {target}, but not durable: directory sync failed ({exc})"
    try:
        os.fsync(dir_fd)
    except OSError as exc:
        if exc.errno in _DIRSYNC_SKIP_ERRNOS:
            return None
        return f"written to {target}, but not durable: directory sync failed ({exc})"
    finally:
        with contextlib.suppress(OSError):
            os.close(dir_fd)
    return None


def write_atomically(
    path: str | Path,
    data: str | bytes,
    *,
    encoding: str = "utf-8",
    new_mode: int = 0o666,
    sweep_stale_temps: bool = False,
    allow_in_place: bool = False,
    expected: NodeIdentity | None = None,
) -> WriteResult:
    """Write data to a file atomically: temp file, fsync, replace.

    The path is classified with `lstat`, never followed; a path
    that cannot be classified for any reason but absence (a
    directory this user may not search) refuses with
    `PermissionError`, never opened to find out. A missing path
    gets its parent directories created. An
    existing regular file keeps its group and permissions:
    the temp file is created `0o600`, then restored to the
    target's group and mode. A group restore that fails
    warns and lands with the group bits and setgid masked
    off, so the file never ends up readable by the writer's
    own group; a mode restore that fails raises before the
    replace. A new file gets `new_mode` under the umask.
    A symlink at the final path is replaced by a new regular
    file with the umask mode: its target is never opened,
    followed or chmodded, and a dangling link creates nothing
    at the path it names. An existing non-regular target that
    is not a link (a FIFO, a device) is written directly at
    the given path, with no temp file. When the directory is
    not writable but an existing regular target is, the write
    raises unless the caller opts in with `allow_in_place`,
    which writes the target in place instead, not atomically.
    With a symlink at the path there is no such fallback and
    the write raises.
    Naming a directory, or a symlink to one, fails with no temp
    file and the link left as it is. Nothing is created or
    replaced in a system location, judged from the nearest
    existing ancestor and every physical directory above it:
    the device directory, a kernel tree (`/proc`, `/sys`), a
    file system mounted below one, or a bind mount of one;
    `/dev/shm` holds ordinary files and is written as usual.
    Such a write refuses with `PermissionError` and leaves the
    location as it is. An existing node that is not a regular
    file is written directly only when it is a stream: a FIFO or
    socket outside the system locations, `/dev/null`,
    `/dev/zero`, `/dev/full` or one of this process's terminals;
    a block device, any other character device and a FIFO or
    socket in a system location refuse with `PermissionError`
    naming the class, before anything is opened.
    A failure leaves the
    previous target bytes in place and removes the temp file.
    After the replace, the parent directory syncs; when that
    fails, the result says not durable and carries a warning
    instead of raising. A temp-file fsync the filesystem does
    not implement warns the same way; any other fsync error
    raises before the replace.

    Args:
        path: File to write, or a stream spelling (`/dev/stdout`
            and friends), written through its open descriptor.
        data: Exact bytes to write, or text encoded with
            `encoding`.
        encoding: Text encoding; UTF-8 always, unless a
            caller names another.
        new_mode: Mode for a new target, under the umask;
            an ordinary create's permissions by default.
        sweep_stale_temps: Also remove exact leftover temp
            names for the target after the replace. The
            caller holds the lock that makes a matching
            temp a leftover from a crashed run.
        allow_in_place: Fall back to rewriting an existing
            regular target in place when the directory refuses
            a temp file. Off by default: the write raises
            instead, leaving the target untouched.
        expected: For that fallback, the node the target must
            still be (a report rewritten after its first write):
            another file at the path refuses, untouched.

    Returns:
        The write result; direct and in-place writes are
        durable with no warnings.

    Raises:
        OSError: The write fails before the replace; the
            target keeps its previous bytes when it had
            any.
    """
    target = Path(path)
    payload = data if isinstance(data, bytes) else data.encode(encoding)
    spelling = path if isinstance(path, str) else str(path)
    descriptor = stream_output_descriptor(spelling)
    if descriptor is not None:
        # A stream spelling names the shell's own descriptor:
        # write through it, as the shell wired it, never
        # reopening (a reopen would truncate an appended file or
        # a redirected stdin). Every other symlink is replaced
        # below, never followed.
        write_through_descriptor(descriptor, payload)
        return WriteResult(durable=True, warnings=())
    try:
        existing = os.lstat(target)
    except FileNotFoundError:
        existing = None
    except OSError as exc:
        # The target cannot be classified (a directory this user
        # may not search, a metadata error): never open it to find
        # out, since an open alone can act on a device. A system
        # location refuses as one; anything else refuses as
        # unjudged.
        _refuse_system_location(target)
        raise _cannot_judge(target, exc) from exc
    if existing is not None and stat.S_ISDIR(existing.st_mode):
        raise IsADirectoryError(errno.EISDIR, "Is a directory", str(target))
    if existing is not None and stat.S_ISLNK(existing.st_mode) and os.path.isdir(target):
        # Classified through the link, never written through it:
        # a link naming a directory refuses as the directory does.
        raise IsADirectoryError(errno.EISDIR, "Is a directory", str(target))
    if (
        existing is not None
        and not stat.S_ISREG(existing.st_mode)
        and not stat.S_ISLNK(existing.st_mode)
    ):
        # Only a stream-like node writes in place: a disk or a
        # device that acts on writes refuses before it is opened,
        # and so does a FIFO or socket the system owns (an init
        # control FIFO in /dev).
        refusal = _device_refusal(existing)
        if refusal is None and _is_stream_node(existing):
            try:
                owned = _in_system_location(target)
            except OSError as exc:
                raise _cannot_judge(target, exc) from exc
            if owned:
                refusal = "refusing to write to a FIFO or socket in a system directory"
        if refusal is not None:
            raise PermissionError(errno.EPERM, refusal, str(target))
        written = _write_directly(target, payload)
        return WriteResult(durable=True, warnings=(), written=written)
    # Replacing a device alias (or creating a file beside the
    # devices) would break it for every process on the host:
    # only stream spellings and existing device nodes write.
    _refuse_system_location(target)
    if existing is None:
        target.parent.mkdir(parents=True, exist_ok=True)
    parent = target.parent
    replacing_regular = existing is not None and stat.S_ISREG(existing.st_mode)
    try:
        fd, tmp = _create_temp_file(
            parent, target.name, mode=0o600 if replacing_regular else new_mode
        )
    except PermissionError:
        if existing is None or not stat.S_ISREG(existing.st_mode):
            raise
        if not allow_in_place:
            raise PermissionError(
                f"cannot write {target} atomically: directory {parent} is not writable"
            )
        # The directory refuses a temp file, but the existing
        # regular target is writable: write it in place, as a
        # plain write does. The temp-name risk this module
        # guards against needs a temp name, which this path
        # never uses, and O_NOFOLLOW keeps it on the file the
        # lstat classified.
        written = _write_in_place(target, payload, expected=expected)
        return WriteResult(durable=True, warnings=(), written=written)
    warnings: list[str] = []
    durable = True
    try:
        try:
            handle = os.fdopen(fd, "wb")
        except BaseException:
            # fdopen did not take ownership of the descriptor.
            with contextlib.suppress(OSError):
                os.close(fd)
            raise
        with handle as f:
            written = _identity(f.fileno())
            f.write(payload)
            f.flush()
            if not _sync_temp_file(f.fileno(), target, warnings):
                durable = False
            if existing is not None and stat.S_ISREG(existing.st_mode):
                restore_mode = stat.S_IMODE(existing.st_mode)
                if os.fstat(f.fileno()).st_gid != existing.st_gid:
                    try:
                        os.fchown(f.fileno(), -1, existing.st_gid)
                    except OSError as exc:
                        # The temp keeps the writer's own group:
                        # mask the group bits and setgid off, so
                        # the file never lands readable by that
                        # group, and say the mode it lands with.
                        restore_mode &= ~0o2070
                        warnings.append(
                            f"could not preserve group {existing.st_gid} on {target}: "
                            f"{exc}; continuing with the temp file's group "
                            f"and mode {restore_mode:o}"
                        )
                # The mode restore is enforced, not best-effort: a
                # failure raises before the replace, so the target
                # keeps its old bytes and mode and the temp file
                # goes. Only the group restore above warns on.
                os.fchmod(f.fileno(), restore_mode)
                if not _sync_temp_file(f.fileno(), target, warnings):
                    durable = False
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    if sweep_stale_temps:
        _sweep_stale_temps(target.parent, target.name)
    sync_warning = _sync_parent_directory(target)
    if sync_warning is not None:
        warnings.append(sync_warning)
        return WriteResult(durable=False, warnings=tuple(warnings), written=written)
    return WriteResult(durable=durable, warnings=tuple(warnings), written=written)


def write_text_atomically(
    path: str | Path, text: str, *, allow_in_place: bool = False
) -> WriteResult:
    """Write text to a file atomically, as UTF-8.

    Delegates to the byte-oriented writer and returns its
    result; callers that ignore the result keep working.
    """
    return write_atomically(path, text, allow_in_place=allow_in_place)
