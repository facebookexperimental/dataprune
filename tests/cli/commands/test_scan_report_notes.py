# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan report notes append to the written report without re-reading it.

A rescan that finds a column absent appends a notes section to
the report it just wrote. The append must work when the report
is stdout or a FIFO, must fail at once when no reader remains,
and must fail the scan when the append cannot land.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from helpers import TESTS_DIR

from dataprune.cli.app import cli


def node_identity(info: os.stat_result):
    """The written-node identity, imported lazily so this file runs on older trees."""
    from dataprune.core.file_output import node_identity as identity

    return identity(info)


_TABLE = "orders"
_UID = "model.test.orders"


def _write_manifest(tmp_path: Path, columns: dict[str, str]) -> Path:
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            _UID: {
                "unique_id": _UID,
                "name": _TABLE,
                "resource_type": "model",
                "relation_name": "db.sch.orders",
                "package_name": "test",
                "schema": "analytics",
                "database": "prod",
                "alias": _TABLE,
                "columns": {n: {"name": n, "data_type": d} for n, d in columns.items()},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1",
            },
        },
        "child_map": {},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _scan_args(tmp_path: Path, store: Path, output: str | None = None) -> list[str]:
    args = [
        "scan",
        "--adapter",
        "dbt",
        "--table",
        _TABLE,
        "--adapter-option",
        f"manifest={tmp_path / 'manifest.json'}",
        "--no-notify",
        "--store",
        str(store),
    ]
    if output is not None:
        args += ["--output", output]
    return args


def _seed_prior_run(tmp_path: Path, cli_runner) -> Path:
    """Scan once with a column the rescan no longer sees."""
    store = tmp_path / "store.db"
    _write_manifest(tmp_path, {"ok": "INT", "gone": "INT"})
    result = cli_runner.invoke(cli, _scan_args(tmp_path, store))
    assert result.exit_code == 0, result.output
    _write_manifest(tmp_path, {"ok": "INT"})
    return store


def _subprocess_env() -> dict[str, str]:
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(TESTS_DIR.parent / "src"), str(TESTS_DIR.parent)]),
    )
    env.pop("COLUMNS", None)
    return env


def _run_scan_subprocess(
    tmp_path: Path, store: Path, output: str, *, timeout: int
) -> tuple[int, bytes, bytes]:
    """Run the rescan in a subprocess; returns (exit code, stdout, stderr)."""
    proc = subprocess.run(
        [sys.executable, "-m", "dataprune", *_scan_args(tmp_path, store, output)],
        capture_output=True,
        cwd=tmp_path,
        env=_subprocess_env(),
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def test_scan_report_notes_reach_stdout_report(tmp_path: Path, cli_runner):
    """--output /dev/stdout: the report and its notes both reach the pipe."""
    store = _seed_prior_run(tmp_path, cli_runner)
    returncode, stdout, stderr = _run_scan_subprocess(tmp_path, store, "/dev/stdout", timeout=120)
    assert returncode == 0, stderr
    assert b"DataPrune Report" in stdout
    assert b"## Columns not in latest scan" in stdout
    assert b"gone not in latest scan" in stdout


class _FifoReader(threading.Thread):
    """Read a FIFO; in hold mode the fd stays open across the first EOF."""

    def __init__(self, fifo: Path, *, hold: bool):
        super().__init__(daemon=True)
        self._fifo = fifo
        self._hold = hold
        self.chunks: list[bytes] = []
        self.stop = threading.Event()

    def run(self) -> None:
        fd = os.open(self._fifo, os.O_RDONLY)
        try:
            while True:
                chunk = os.read(fd, 65536)
                if chunk:
                    self.chunks.append(chunk)
                    continue
                if not self._hold or self.stop.is_set():
                    return
                time.sleep(0.02)
        finally:
            os.close(fd)

    def data(self) -> bytes:
        return b"".join(self.chunks)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFO support")
def test_scan_report_notes_reach_fifo_reader_that_stays_open(tmp_path: Path, cli_runner):
    """A FIFO reader holding the pipe open gets the report, then the notes."""
    store = _seed_prior_run(tmp_path, cli_runner)
    fifo = tmp_path / "report.md"
    os.mkfifo(fifo)
    reader = _FifoReader(fifo, hold=True)
    reader.start()
    try:
        returncode, _stdout, stderr = _run_scan_subprocess(tmp_path, store, str(fifo), timeout=60)
    finally:
        reader.stop.set()
        reader.join(timeout=10)
    assert returncode == 0, stderr
    data = reader.data()
    assert b"DataPrune Report" in data
    notes_at = data.index(b"## Columns not in latest scan")
    assert data.index(b"DataPrune Report") < notes_at
    assert b"gone not in latest scan" in data[notes_at:]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFO support")
def test_scan_report_notes_fail_when_fifo_reader_leaves(tmp_path: Path, cli_runner):
    """Notes meeting a report swapped for a new FIFO fail at once, not by hanging.

    The child replaces the written report with a new FIFO before
    the notes append runs: that FIFO is a different node from
    the written report, so the append refuses before any open,
    and no thread races the child's save.
    """
    store = _seed_prior_run(tmp_path, cli_runner)
    report = tmp_path / "report.md"
    script = (
        "import os, sys\n"
        "import dataprune.services.scan as scan_service\n"
        "_write_report = scan_service.write_report\n"
        "def _swap_to_fifo(result, output_path=None, **kwargs):\n"
        "    written = _write_report(result, output_path, **kwargs)\n"
        "    if written is not None:\n"
        "        os.unlink(written.path)\n"
        "        os.mkfifo(written.path)\n"
        "    return written\n"
        "scan_service.write_report = _swap_to_fifo\n"
        "sys.argv = ['dataprune', *sys.argv[1:]]\n"
        "from dataprune._entry import main\n"
        "main()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, *_scan_args(tmp_path, store, str(report))],
        capture_output=True,
        cwd=tmp_path,
        env=_subprocess_env(),
        timeout=60,
    )
    returncode, _stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    assert returncode == 1, stderr
    assert b"had report failures (results saved)" in stderr
    # The FIFO is a different node from the written report, so the
    # append refuses before any open; the reader-less open itself is
    # pinned by test_append_to_a_reader_less_fifo_fails_at_once.
    assert b"changed after it was written" in stderr


@pytest.mark.requires_nonroot
def test_failed_report_notes_rewrite_fails_scan(tmp_path: Path, monkeypatch, cli_runner):
    """A report with no writable path after writing: exit 1, body byte-identical.

    The notes rewrite replaces the file, so a merely read-only
    file in a writable directory takes the notes. Removing the
    directory's write permission as well as the file's leaves
    the rewrite no path: neither the temp file nor the
    in-place fallback can land.
    """
    import dataprune.services.scan as scan_service

    store = _seed_prior_run(tmp_path, cli_runner)
    reports = tmp_path / "reports"
    reports.mkdir()
    report = reports / "report.md"
    original_write_report = scan_service.write_report
    written: list[bytes] = []

    def readonly_write_report(result, output_path=None, **kwargs):
        written_report = original_write_report(result, output_path, **kwargs)
        if written_report is not None:
            written.append(written_report.path.read_bytes())
            written_report.path.chmod(0o444)
            reports.chmod(0o555)
        return written_report

    monkeypatch.setattr(scan_service, "write_report", readonly_write_report)
    try:
        result = cli_runner.invoke(cli, _scan_args(tmp_path, store, str(report)))
        body = report.read_bytes()
    finally:
        reports.chmod(0o755)
        report.chmod(0o644)
    assert result.exception is None or isinstance(result.exception, SystemExit), result.output
    assert result.exit_code == 1, result.output
    assert "had report failures (results saved)" in result.stderr
    assert written and body == written[0]
    assert b"Columns not in latest scan" not in body


def test_append_failure_with_empty_message_names_only_the_error_class(tmp_path: Path, monkeypatch):
    """An append failure with no message reads as the class alone, no dangling colon."""
    import dataprune.cli.commands.scan as scan_module

    def failing_open(path, _written, **_kwargs):
        raise OSError("")

    monkeypatch.setattr(scan_module, "open_report_for_append", failing_open)
    error, warnings = scan_module._append_report_notes(
        tmp_path / "report.md",
        [("Columns not in latest scan", ["gone absent"])],
        report_text="# report\n",
    )
    assert error == "OSError"
    assert warnings == ()


def test_notes_append_through_report_symlink(tmp_path: Path) -> None:
    """Notes to a symlinked report land in the target; the link stays."""
    import dataprune.cli.commands.scan as scan_module

    target = tmp_path / "report.md"
    target.write_text("# report\n", encoding="utf-8")
    link = tmp_path / "link.md"
    link.symlink_to(target)
    written = os.stat(target)
    error, warnings = scan_module._append_report_notes(
        link,
        [("Columns not in latest scan", ["gone absent"])],
        report_text="# report\n",
        report_written=node_identity(written),
    )
    assert error is None
    assert warnings == ()
    assert link.is_symlink()
    assert "gone absent" in target.read_text(encoding="utf-8")


def test_notes_rewrite_returns_its_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The notes rewrite returns the write's warnings with no error."""
    import errno

    import dataprune.cli.commands.scan as scan_module

    report = tmp_path / "report.md"
    report.write_text("# report\n", encoding="utf-8")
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
    error, warnings = scan_module._append_report_notes(
        report,
        [("Columns not in latest scan", ["gone absent"])],
        report_text="# report\n",
    )
    assert error is None
    assert len(warnings) == 1
    assert "could not preserve group" in warnings[0]
    assert "gone absent" in report.read_text(encoding="utf-8")


def test_notes_rewrite_warning_surfaces_through_report_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """A notes-rewrite warning reaches report_warning's stderr line."""
    import errno
    from unittest import mock

    import dataprune.cli.commands.scan as scan_module
    from dataprune.services.scan import SavedTableInfo

    report = tmp_path / "report.md"
    report.write_text("# report\n", encoding="utf-8")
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
    reporter = scan_module.CliScanReporter(store_path=None)
    saved = SavedTableInfo(
        outcome_kind="proposed",
        new_count=0,
        unchanged_count=0,
        total=0,
        store_path="s.db",
        revoked=[],
        resets=[],
        schema_reset_columns=[],
        report_path=report,
        run_id="run-test",
        report_text="# report\n",
        report_write_path=report,
    )
    rec = mock.Mock(column="c", absent_since_run_id="run-test", state="proposed")
    reporter.table_saved_absent("t", saved, [rec])
    err = capsys.readouterr().err
    assert "Warning: could not preserve group" in err
    assert "not in latest scan" in report.read_text(encoding="utf-8")


def test_report_notes_refuse_link_swap_to_store(tmp_path: Path, cli_runner, monkeypatch) -> None:
    """Notes refuse when the written report is swapped for a link mid-scan.

    The report replaces the link it was given. Swapping a link to a
    store in after the report write and before the notes makes the
    notes refuse: the store's bytes and the old link target stay
    unchanged.
    """
    import dataprune.cli.commands.scan as scan_module

    monkeypatch.chdir(tmp_path)
    store = _seed_prior_run(tmp_path, cli_runner)
    victim = tmp_path / "victim.db"
    victim.write_bytes(store.read_bytes())
    before = victim.read_bytes()
    (tmp_path / "target.md").write_text("old\n", encoding="utf-8")
    (tmp_path / "link.md").symlink_to(tmp_path / "target.md")
    real_append = scan_module._append_report_notes
    swapped = False

    def _swap_then_append(
        report_path: Path,
        sections: list[tuple[str, list[str]]],
        *,
        report_text: str | None,
        **kwargs,
    ) -> tuple[str | None, tuple[str, ...]]:
        nonlocal swapped
        if not swapped:
            swapped = True
            (tmp_path / "link.md").unlink()
            (tmp_path / "link.md").symlink_to(victim)
        return real_append(report_path, sections, report_text=report_text, **kwargs)

    monkeypatch.setattr(scan_module, "_append_report_notes", _swap_then_append)
    result = cli_runner.invoke(cli, _scan_args(tmp_path, store, "link.md"))
    assert swapped
    assert os.readlink(tmp_path / "link.md") == str(victim)
    assert victim.read_bytes() == before
    assert result.exit_code == 1, result.output
    assert (
        "refusing to append to a report path that changed after it was written: 'link.md'"
        in result.stderr
    ), result.output
    assert (tmp_path / "target.md").read_bytes() == b"old\n"


def test_rescan_notes_bytes_for_regular_report(tmp_path: Path, cli_runner, monkeypatch) -> None:
    """Guard: a non-link report's notes land byte-identically.

    Only the absent-since run id varies; the rest of the block
    is pinned byte for byte.
    """
    import re

    monkeypatch.chdir(tmp_path)
    store = _seed_prior_run(tmp_path, cli_runner)
    result = cli_runner.invoke(cli, _scan_args(tmp_path, store, "report.md"))
    assert result.exit_code == 0, result.output
    body = (tmp_path / "report.md").read_bytes()
    block = re.search(
        rb"\n\n## Columns not in latest scan\n\n"
        rb"- gone not in latest scan \(absent since run [0-9a-f]{32}\)"
        rb" \xe2\x80\x94 approval and emit withheld until it reappears\n\Z",
        body,
    )
    assert block is not None
    assert body.count(b"## Columns not in latest scan") == 1


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFO support")
def test_append_to_a_reader_less_fifo_fails_at_once(tmp_path: Path) -> None:
    """The written FIFO with no reader left fails the append at once, never hanging."""
    import errno

    import dataprune.cli.commands.scan as scan_module

    fifo = tmp_path / "report.fifo"
    os.mkfifo(fifo)
    node = os.lstat(fifo)
    error, warnings = scan_module._append_report_notes(
        fifo,
        [("Columns not in latest scan", ["gone absent"])],
        report_text=None,
        report_written=node_identity(node),
    )
    assert error is not None and f"Errno {errno.ENXIO}" in error
    assert warnings == ()


def test_notes_never_follow_a_link_swapped_in_after_the_write(tmp_path: Path) -> None:
    """A report path swapped for a link after the write refuses; nothing is appended."""
    import dataprune.cli.commands.scan as scan_module

    fifo = tmp_path / "report.fifo"
    os.mkfifo(fifo)
    node = os.lstat(fifo)
    elsewhere = tmp_path / "elsewhere.md"
    elsewhere.write_text("other\n", encoding="utf-8")
    fifo.unlink()
    fifo.symlink_to(elsewhere)
    error, _warnings = scan_module._append_report_notes(
        fifo,
        [("Columns not in latest scan", ["gone absent"])],
        report_text=None,
        report_written=node_identity(node),
    )
    assert error is not None and "changed after it was written" in error
    assert elsewhere.read_text(encoding="utf-8") == "other\n"


@pytest.mark.skipif(not Path("/dev/random").exists(), reason="needs /dev/random")
def test_notes_never_reach_a_device_swapped_in_after_the_write(tmp_path: Path) -> None:
    """A report path swapped for a link to a device refuses before anything opens it."""
    import dataprune.cli.commands.scan as scan_module

    fifo = tmp_path / "report.fifo"
    os.mkfifo(fifo)
    node = os.lstat(fifo)
    fifo.unlink()
    fifo.symlink_to("/dev/random")
    opened: list[str] = []
    real_open = os.open

    def spy(path, *args, **kwargs):
        opened.append(os.fspath(path) if not isinstance(path, int) else "")
        return real_open(path, *args, **kwargs)

    os.open = spy  # os-patch: records every open and passes each one to the original
    try:
        error, _warnings = scan_module._append_report_notes(
            fifo,
            [("Columns not in latest scan", ["gone absent"])],
            report_text=None,
            report_written=node_identity(node),
        )
    finally:
        os.open = real_open
    assert error is not None and "changed after it was written" in error
    assert "/dev/random" not in opened


def test_reader_less_fifo_error_names_the_spelling_given(tmp_path: Path, monkeypatch) -> None:
    """The append's own error names the report as the user spelled it."""
    import dataprune.cli.commands.scan as scan_module

    monkeypatch.chdir(tmp_path)
    os.mkfifo("report.fifo")
    node = os.lstat("report.fifo")
    error, _warnings = scan_module._append_report_notes(
        tmp_path / "report.fifo",
        [("Columns not in latest scan", ["gone absent"])],
        report_text=None,
        report_written=node_identity(node),
        shown_path="report.fifo",
    )
    assert error is not None and "'report.fifo'" in error
    assert str(tmp_path) not in error


@pytest.mark.requires_nonroot
def test_in_place_rewrite_refuses_a_report_swapped_after_the_write(tmp_path: Path) -> None:
    """In a directory that refuses temp files, a swapped report is never rewritten."""
    import dataprune.cli.commands.scan as scan_module

    reports = tmp_path / "reports"
    reports.mkdir()
    report = reports / "report.md"
    report.write_text("# report\n", encoding="utf-8")
    node = os.stat(report)
    other = reports / "other.md"
    other.write_text("someone else's file\n", encoding="utf-8")
    os.replace(other, report)
    reports.chmod(0o555)
    try:
        error, _warnings = scan_module._append_report_notes(
            report,
            [("Columns not in latest scan", ["gone absent"])],
            report_text="# report\n",
            report_written=node_identity(node),
        )
        body = report.read_text(encoding="utf-8")
    finally:
        reports.chmod(0o755)
    assert error is not None and "changed after it was written" in error
    assert body == "someone else's file\n"


@pytest.mark.requires_nonroot
def test_in_place_rewrite_lands_on_the_written_report(tmp_path: Path) -> None:
    """In a directory that refuses temp files, the written report still takes its notes."""
    import dataprune.cli.commands.scan as scan_module

    reports = tmp_path / "reports"
    reports.mkdir()
    report = reports / "report.md"
    report.write_text("# report\n", encoding="utf-8")
    node = os.stat(report)
    reports.chmod(0o555)
    try:
        error, _warnings = scan_module._append_report_notes(
            report,
            [("Columns not in latest scan", ["gone absent"])],
            report_text="# report\n",
            report_written=node_identity(node),
        )
        body = report.read_text(encoding="utf-8")
    finally:
        reports.chmod(0o755)
    assert error is None
    assert body.startswith("# report\n") and "gone absent" in body


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFO support")
def test_notes_refuse_a_fifo_that_reuses_the_report_inode(tmp_path: Path, monkeypatch) -> None:
    """A FIFO made where the report was, at the same inode number, still refuses.

    Whether a file system hands the new FIFO the old inode number
    varies, so the reuse is simulated: the FIFO reports the written
    report's device and inode, and only its type tells them apart.
    """
    import dataprune.cli.commands.scan as scan_module

    report = tmp_path / "report.md"
    report.write_text("# report\n", encoding="utf-8")
    written = node_identity(os.stat(report))
    report.unlink()
    os.mkfifo(report)
    fifo = os.lstat(report)
    reader = os.open(report, os.O_RDONLY | os.O_NONBLOCK)
    real_lstat = os.lstat
    real_fstat = os.fstat

    def reusing(info: os.stat_result) -> os.stat_result:
        if (info.st_dev, info.st_ino) != (fifo.st_dev, fifo.st_ino):
            return info
        return os.stat_result((info.st_mode, written[1], written[0], *tuple(info)[3:10]))

    def fake_lstat(path, *args, **kwargs):
        return reusing(real_lstat(path, *args, **kwargs))

    def fake_fstat(fd, *args, **kwargs):
        return reusing(real_fstat(fd, *args, **kwargs))

    monkeypatch.setattr(os, "lstat", fake_lstat)
    monkeypatch.setattr(os, "fstat", fake_fstat)
    try:
        error, _warnings = scan_module._append_report_notes(
            report,
            [("Columns not in latest scan", ["gone absent"])],
            report_text="# report\n",
            report_written=written,
        )
        monkeypatch.undo()
        assert os.read(reader, 64) == b""
    finally:
        os.close(reader)
    assert error is not None and "changed after it was written" in error


def _refuse_temp_and_swap(monkeypatch, target: Path, swap) -> None:
    """Refuse the notes rewrite a temp file, running ``swap`` on the report first.

    That sends the rewrite down the in-place fallback onto
    whatever ``swap`` leaves at the path.
    """
    import errno

    import dataprune.core.file_output as file_output

    def refuse_temp(*_args, **_kwargs):
        swap()
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(file_output, "_create_temp_file", refuse_temp)


def _rewrite_notes(tmp_path: Path, monkeypatch, swap) -> tuple[str | None, str]:
    """Rewrite a regular report's notes after ``swap``; returns (error, logged text)."""
    import logging

    import dataprune.cli.commands.scan as scan_module

    monkeypatch.chdir(tmp_path)
    report = tmp_path / "report.md"
    report.write_text("# report\n", encoding="utf-8")
    written = node_identity(os.stat(report))
    _refuse_temp_and_swap(monkeypatch, report, lambda: swap(report))
    records: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    handler = _Capture(level=logging.WARNING)
    scan_module.logger.addHandler(handler)
    try:
        error, _warnings = scan_module._append_report_notes(
            report,
            [("Columns not in latest scan", ["gone absent"])],
            report_text="# report\n",
            report_written=written,
            shown_path="report.md",
        )
    finally:
        scan_module.logger.removeHandler(handler)
    return error, "\n".join(records)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFO support")
def test_rewrite_of_a_report_raced_to_a_fifo_names_the_spelling_given(tmp_path, monkeypatch):
    """The in-place rewrite meeting a reader-less FIFO names the report as given."""
    import errno

    def to_fifo(report: Path) -> None:
        report.unlink()
        os.mkfifo(report)

    error, logged = _rewrite_notes(tmp_path, monkeypatch, to_fifo)
    assert error is not None and f"Errno {errno.ENXIO}" in error
    assert "'report.md'" in error
    assert str(tmp_path) not in error
    assert "report.md" in logged and str(tmp_path) not in logged


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFO support")
def test_rewrite_refusing_a_non_regular_report_names_the_spelling_given(tmp_path, monkeypatch):
    """The in-place rewrite refusing a FIFO with a reader names the report as given."""
    readers: list[int] = []

    def to_fifo_with_reader(report: Path) -> None:
        report.unlink()
        os.mkfifo(report)
        readers.append(os.open(report, os.O_RDONLY | os.O_NONBLOCK))

    try:
        error, logged = _rewrite_notes(tmp_path, monkeypatch, to_fifo_with_reader)
        assert os.read(readers[0], 64) == b""
    finally:
        for fd in readers:
            os.close(fd)
    assert error is not None and "no longer a regular file" in error
    assert "'report.md'" in error
    assert str(tmp_path) not in error and str(tmp_path) not in logged


def test_rewrite_refusing_a_swapped_report_names_the_spelling_given(tmp_path, monkeypatch):
    """The in-place rewrite refusing another file at the path names the report as given."""

    def to_other_file(report: Path) -> None:
        other = report.with_name("other.md")
        other.write_text("someone else's file\n", encoding="utf-8")
        os.replace(other, report)

    error, logged = _rewrite_notes(tmp_path, monkeypatch, to_other_file)
    assert error is not None and "changed after it was written" in error
    assert "'report.md'" in error
    assert str(tmp_path) not in error and str(tmp_path) not in logged
    assert (tmp_path / "report.md").read_text(encoding="utf-8") == "someone else's file\n"


def _rewrite_notes_with(tmp_path: Path, monkeypatch, inject) -> tuple[str | None, str, Path]:
    """Rewrite a regular report's notes with ``inject`` applied; (error, logged, report)."""
    import logging

    import dataprune.cli.commands.scan as scan_module

    monkeypatch.chdir(tmp_path)
    report = tmp_path / "report.md"
    report.write_text("# report\n", encoding="utf-8")
    written = node_identity(os.stat(report))
    inject(report)
    records: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    handler = _Capture(level=logging.WARNING)
    scan_module.logger.addHandler(handler)
    try:
        error, _warnings = scan_module._append_report_notes(
            report,
            [("Columns not in latest scan", ["gone absent"])],
            report_text="# report\n",
            report_written=written,
            shown_path="report.md",
        )
    finally:
        scan_module.logger.removeHandler(handler)
    return error, "\n".join(records), report


def test_rewrite_temp_creation_failure_names_the_spelling_given(tmp_path, monkeypatch):
    """A temp file the rewrite cannot create (a read-only file system) is named as the report."""
    import errno
    import secrets

    import dataprune.core.file_output as file_output

    def inject(_report: Path) -> None:
        def read_only(parent, name, *, mode):
            temp = parent / f".{name}.{secrets.token_hex(8)}.tmp"
            raise OSError(errno.EROFS, "Read-only file system", str(temp))

        monkeypatch.setattr(file_output, "_create_temp_file", read_only)

    error, logged, report = _rewrite_notes_with(tmp_path, monkeypatch, inject)
    assert error == f"OSError: [Errno {errno.EROFS}] Read-only file system: 'report.md'"
    assert str(tmp_path) not in logged
    assert report.read_text(encoding="utf-8") == "# report\n"


def test_rewrite_replace_failure_names_the_spelling_given(tmp_path, monkeypatch):
    """A replace onto the report that fails names the report as given, not both temp and target."""
    import errno

    def inject(report: Path) -> None:
        real_replace = os.replace

        def busy(src, dst, *args, **kwargs):
            if os.fspath(dst) == str(report):
                raise OSError(
                    errno.EBUSY, "Device or resource busy", os.fspath(src), None, os.fspath(dst)
                )
            return real_replace(src, dst, *args, **kwargs)

        monkeypatch.setattr(os, "replace", busy)

    error, logged, report = _rewrite_notes_with(tmp_path, monkeypatch, inject)
    assert error == f"OSError: [Errno {errno.EBUSY}] Device or resource busy: 'report.md'"
    assert str(tmp_path) not in logged
    assert report.read_text(encoding="utf-8") == "# report\n"
    assert not list(tmp_path.glob(".report.md.*.tmp"))


@pytest.mark.parametrize(
    ("filename", "filename2", "renamed"),
    [
        ("{dir}/report.md", None, True),
        ("{dir}/.report.md.0123456789abcdef.tmp", None, True),
        ("{dir}/.report.md.0123456789abcdef.tmp", "{dir}/report.md", True),
        ("{dir}/other.md", None, False),
        ("{dir}/.other.md.0123456789abcdef.tmp", None, False),
        ("{dir}/.report.md.tmp", None, False),
        ("{dir}/.report.md.0123456789abcde.tmp", None, False),
        ("{dir}/elsewhere/.report.md.0123456789abcdef.tmp", None, False),
        ("{dir}/other.md", "{dir}/third.md", False),
    ],
    ids=[
        "report",
        "temp-sibling",
        "replace-onto-report",
        "other-file",
        "other-reports-temp",
        "near-miss-name",
        "near-miss-length",
        "temp-in-another-directory",
        "unrelated-pair",
    ],
)
def test_only_the_report_and_its_temp_files_are_renamed(tmp_path, filename, filename2, renamed):
    """An error is renamed only when it names the report or a temp file made for it."""
    import errno

    import dataprune.cli.commands.scan as scan_module

    report = tmp_path / "report.md"
    first = filename.format(dir=tmp_path)
    second = filename2.format(dir=tmp_path) if filename2 is not None else None
    exc = OSError(errno.EBUSY, "Device or resource busy", first, None, second)
    named = scan_module._named_as_shown(exc, report, "report.md")
    if renamed:
        assert str(named) == f"[Errno {errno.EBUSY}] Device or resource busy: 'report.md'"
    else:
        assert named is exc
