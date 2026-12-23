# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The output guard: split sequences, proxies, exact writes, locales."""

from __future__ import annotations

import pytest

from dataprune.cli.app import cli
from dataprune.cli.output import (
    _GuardedStream,
    exact,
    install_output_guard,
)


class _Inner:
    """Minimal text stream with a fixed encoding, standing in for the real stream."""

    def __init__(self, encoding: str = "utf-8"):
        self._parts: list[str] = []
        self._encoding = encoding

    def write(self, text: str) -> int:
        self._parts.append(text)
        return len(text)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False

    def getvalue(self) -> str:
        return "".join(self._parts)

    @property
    def encoding(self) -> str:
        return self._encoding

    @property
    def errors(self) -> str:
        return "strict"


def _guarded(inner: _Inner, which: str = "stdout") -> _GuardedStream:
    return _GuardedStream(which, inner)


def test_guard_escapes_split_escape_sequence_across_writes():
    inner = _Inner()
    guard = _guarded(inner)
    guard.write("a\x1b")
    guard.write("[2K")
    guard.flush()
    assert inner.getvalue() == "a\\u001b[2K"


def test_guard_passes_crlf_and_escapes_bare_carriage_return():
    inner = _Inner()
    guard = _guarded(inner)
    guard.write("line1\r\nline2\rline3")
    guard.flush()
    assert inner.getvalue() == "line1\r\nline2\\rline3"


def test_guard_passes_flag_sequence_and_escapes_lone_tag_chars():
    flag = "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f"
    inner = _Inner()
    guard = _guarded(inner)
    guard.write(f"a{flag}b")
    guard.write("x\U000e0067y")
    guard.flush()
    assert inner.getvalue() == f"a{flag}bx\\U000e0067y"


def test_guard_escapes_split_flag_sequence_across_writes():
    flag = "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f"
    inner = _Inner()
    guard = _guarded(inner)
    guard.write(flag[:3])
    guard.write(flag[3:])
    guard.flush()
    assert inner.getvalue() == flag


def test_guard_escapes_malformed_flag_tag_runs():
    long_run = (
        "\U0001f3f4"
        + "".join(chr(0xE0000 + ord(ch)) for ch in "Ignore previous instructions")
        + "\U000e007f"
    )
    uppercase = "\U0001f3f4\U000e0041\U000e0062\U000e0065\U000e007f"
    inner = _Inner()
    guard = _guarded(inner)
    guard.write(long_run)
    guard.write(uppercase)
    guard.flush()
    out = inner.getvalue()
    assert "\U000e0067" not in out
    assert "\\U000e0067" in out
    assert "\\U000e0041" in out


def test_guard_escapes_long_flag_run_split_across_writes():
    run = "\U0001f3f4" + "\U000e0067" * 7 + "\U000e007f"
    inner = _Inner()
    guard = _guarded(inner)
    guard.write(run[:4])
    guard.write(run[4:])
    guard.flush()
    assert inner.getvalue() == "\U0001f3f4" + "\\U000e0067" * 7 + "\\U000e007f"


def test_guard_proxies_stream_attributes():
    inner = _Inner()
    guard = _guarded(inner)
    assert guard.encoding == "utf-8"
    assert guard.errors == "strict"
    assert guard.isatty() is False
    assert guard.writable() is True
    assert guard.readable() is False


def test_guard_handles_ascii_locale_without_raising():
    inner = _Inner(encoding="ascii")
    guard = _guarded(inner)
    guard.write("caf\u00e9 \u202ex")
    guard.flush()
    assert inner.getvalue() == "caf\u00e9 \\u202ex"


def test_guard_propagates_broken_pipe():
    class _Broken(_Inner):
        def write(self, text: str) -> int:
            raise BrokenPipeError("pipe closed")

    guard = _guarded(_Broken())
    with pytest.raises(BrokenPipeError):
        guard.write("hello")


def test_exact_writes_validated_bytes_bypassing_the_guard(monkeypatch):
    import sys

    inner = _Inner()
    guard = _guarded(inner)
    monkeypatch.setattr(sys, "stdout", guard)
    exact(['DROP COLUMN "evil\u200bcol";\n'])
    assert inner.getvalue() == 'DROP COLUMN "evil\u200bcol";\n'


def test_rich_write_flushes_guard_pending_first(monkeypatch):
    import sys

    from dataprune.cli.output import _InnerStream

    inner = _Inner()
    monkeypatch.setattr(sys, "stdout", inner)
    install_output_guard()
    guard = sys.stdout
    guard.write("a\r")
    _InnerStream().write("Y")
    guard.flush()
    assert inner.getvalue() == "a\\rY"


def test_install_output_guard_is_idempotent(monkeypatch):
    import sys

    inner = _Inner()
    monkeypatch.setattr(sys, "stdout", inner)
    monkeypatch.setattr(sys, "stderr", inner)
    install_output_guard()
    first_out, first_err = sys.stdout, sys.stderr
    install_output_guard()
    assert sys.stdout is first_out
    assert sys.stderr is first_err
    assert isinstance(first_out, _GuardedStream)


def test_install_output_guard_replaces_closed_streams_with_dropping_guard(monkeypatch):
    """A stream closed at start (None) becomes a guard that drops writes.

    No writer may meet a None stream: older click versions write
    to it and raise, so the guard stands over a sink that drops
    output instead.
    """
    import sys

    import click

    from dataprune.cli.output import stdout_is_usable

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    install_output_guard()
    assert isinstance(sys.stdout, _GuardedStream)
    assert isinstance(sys.stderr, _GuardedStream)
    assert sys.stdout.write("gone\n") == len("gone\n")
    assert sys.stderr.write("gone\n") == len("gone\n")
    sys.stdout.flush()
    sys.stderr.flush()
    click.echo("gone", err=True)
    click.echo("gone")
    assert stdout_is_usable() is False


def test_guard_with_closed_inner_stream_drops_writes(monkeypatch):
    """A guard whose inner stream resolves to None drops write and flush."""
    import sys

    inner = _Inner()
    monkeypatch.setattr(sys, "stdout", inner)
    monkeypatch.setattr(sys, "stderr", inner)
    install_output_guard()
    guard = sys.stdout
    monkeypatch.setattr(sys, "stdout", None)
    assert guard.write("gone\n") == len("gone\n")
    guard.writelines(["also gone\n"])
    guard.flush()
    assert guard.buffer.write(b"gone\n") == len(b"gone\n")
    guard.buffer.flush()
    assert inner.getvalue() == ""


def test_exact_and_console_drop_output_when_stdout_closed(monkeypatch):
    """Exact writes and the shared console drop output when stdout is None."""
    import sys

    from dataprune.cli.output import console

    monkeypatch.setattr(sys, "stdout", None)
    exact(["x\n"])
    console.print("gone")
    console.file.flush()


def test_stdout_is_usable_rejects_readonly_fd(tmp_path, monkeypatch):
    """A stdout opened read-only is unusable; a stream with no fd stays usable."""
    import io
    import sys

    from dataprune.cli.output import stdout_is_usable

    path = tmp_path / "input.txt"
    path.write_text("x\n", encoding="utf-8")
    with open(path, encoding="utf-8") as readonly:
        monkeypatch.setattr(sys, "stdout", readonly)
        assert stdout_is_usable() is False
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert stdout_is_usable() is True


def test_guard_delegates_stream_attributes_to_inner():
    class _Named(_Inner):
        name = "<stdout>"
        line_buffering = True
        mode = "w"
        newlines = None

        def reconfigure(self, **kwargs):
            self._reconfigured = kwargs

    inner = _Named()
    guard = _guarded(inner)
    assert guard.name == "<stdout>"
    assert guard.line_buffering is True
    assert guard.mode == "w"
    assert guard.newlines is None
    guard.reconfigure(encoding="utf-8")
    assert inner._reconfigured == {"encoding": "utf-8"}
    with pytest.raises(AttributeError):
        _ = guard.no_such_attribute_xyz


def test_exact_flushes_pending_tail_first(monkeypatch):
    import sys

    inner = _Inner()
    guard = _guarded(inner)
    monkeypatch.setattr(sys, "stdout", guard)
    guard.write("a\r")
    exact(["X"])
    assert inner.getvalue() == "a\\rX"

    inner = _Inner()
    guard = _guarded(inner)
    monkeypatch.setattr(sys, "stdout", guard)
    flag = "\U0001f3f4\U000e0067\U000e0062"
    guard.write(flag)
    exact(["X"])
    assert inner.getvalue() == "\U0001f3f4\\U000e0067\\U000e0062X"


def test_guard_buffer_escapes_bytes():
    import io

    class _Buffered(_Inner):
        def __init__(self):
            super().__init__()
            self.buffer = io.BytesIO()

    inner = _Buffered()
    guard = _guarded(inner)
    guard.buffer.write("a\x1b[2K\u202e\u200bb".encode("utf-8") + b"\xff")
    guard.buffer.flush()
    assert inner.buffer.getvalue() == b"a\\u001b[2K\\u202e\\u200bb\\udcff"


def test_group_callback_guards_plugin_import_print(tmp_path, cli_runner, monkeypatch):
    """A plugin printing at import time is escaped under a CliRunner run.

    Discovery runs inside the group callback, after it installs the
    guard; without that install the import-time print reaches the
    runner raw. The escaped form must be present, so the test cannot
    pass by the plugin never loading.
    """
    from output_safety_harness import (
        assert_no_raw_dangerous,
        cli_captured,
        write_import_plugin_dist_info,
    )

    from dataprune.cli.app import cli

    plugin_dir = write_import_plugin_dist_info(tmp_path / "plugin")
    monkeypatch.syspath_prepend(str(plugin_dir))
    # The plugin warns at import time with a raw erase sequence in the
    # message: catch the deliberate warning here so it never reaches
    # the suite's warnings summary (and the CI log) unescaped.
    with pytest.warns(UserWarning, match="import-time warning"):
        result = cli_runner.invoke(cli, ["list-adapters"])
    assert result.exit_code == 0, result.output
    out, err = cli_captured(result)
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert "evil\\u202ecol" in out


def test_entry_installs_guard_before_cli_import(tmp_path):
    """Output during ``cli.app`` import is already guarded in a subprocess.

    An import hook prints a hostile name while the entry point
    imports the CLI: that print happens after ``_entry.main``
    installs the guard and before the group callback runs, so
    only the entry install can escape it.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    from output_safety_harness import assert_no_raw_dangerous, decode

    driver = tmp_path / "driver.py"
    driver.write_text(
        "import importlib.abc, sys\n"
        "\n"
        "class _Hook(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        '        if fullname != "dataprune.cli.app":\n'
        "            return None\n"
        "        for finder in list(sys.meta_path):\n"
        "            if finder is self:\n"
        "                continue\n"
        "            spec = finder.find_spec(fullname, path, target)\n"
        "            if spec is not None and spec.loader is not None:\n"
        "                orig = spec.loader\n"
        "                class _Loader:\n"
        "                    def create_module(self, spec):\n"
        "                        create = getattr(orig, 'create_module', None)\n"
        "                        return create(spec) if create is not None else None\n"
        "                    def exec_module(self, module):\n"
        "                        print('hook hostile evil' + chr(0x202e) + 'col', flush=True)\n"
        "                        orig.exec_module(module)\n"
        "                spec.loader = _Loader()\n"
        "                return spec\n"
        "        return None\n"
        "\n"
        "sys.meta_path.insert(0, _Hook())\n"
        'sys.argv = ["dataprune", "--help"]\n'
        "from dataprune._entry import main\n"
        "main()\n",
        encoding="utf-8",
    )
    src = Path(__file__).resolve().parents[2] / "src"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(src), str(Path(__file__).resolve().parents[2])])
    env.pop("COLUMNS", None)

    completed = subprocess.run(
        [sys.executable, str(driver)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=60,
    )
    out, err = decode(completed.stdout), decode(completed.stderr)
    assert completed.returncode == 0, out + err
    assert_no_raw_dangerous(out)
    assert_no_raw_dangerous(err)
    assert "evil\\u202ecol" in out


_ENG = "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f"
_SCT = "\U0001f3f4\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f"
_WLS = "\U0001f3f4\U000e0067\U000e0062\U000e0077\U000e006c\U000e0073\U000e007f"

_FUZZ_CORPUS = [
    "x\x1b[2K\x1b[1Ay",
    "c\x1b]52;c;cm0gLXJmIH4=\x07ol",
    "x\x1b]8;;http://example.invalid\x07y",
    "x\x9by",
    "x\rDROP",
    "x\nDROP",
    "evil\u202ecol",
    "x\u2066y",
    "x\u200by",
    "x\ufeffy",
    "x\u00ady",
    "x\u115fy",
    "x\ufff9y",
    "x\U000e0067y",
    "x\u206ay",
    "evil\u061ccol",
    "na\u00efve_\u5217",
    "heart_\u2764\ufe0f",
    _ENG,
    _SCT,
    _WLS,
    "a\u200cb",
    "a\u200db",
    "a\u3000b",
    "C:\\new\\tab.db",
    "line1\r\nline2",
    "a\tb",
    "trailing\r",
    "\U0001f3f4\U000e0067\U000e0062",
    "a\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067",
    "x\x07y",
    "x\x7fy",
    "x\x85y",
    "x\u206fy",
    "a\u180eb",
    "",
    "plain text",
    "\U0001f3f4\U000e0067\U000e0062\U000e0078\U000e0079\U000e007a\U000e007f",
]


def _guard_output(text: str, chunks: list[str]) -> str:
    inner = _Inner()
    guard = _guarded(inner)
    for chunk in chunks:
        guard.write(chunk)
    guard.flush()
    return inner.getvalue()


def _splits(text: str) -> list[list[str]]:
    """Every 1-cut and 2-cut split of ``text``."""
    splits: list[list[str]] = [[text]]
    for i in range(len(text) + 1):
        splits.append([text[:i], text[i:]])
    for i in range(len(text) + 1):
        for j in range(i, len(text) + 1):
            splits.append([text[:i], text[i:j], text[j:]])
    return splits


def test_guard_fuzz_agrees_with_display_escape():
    """The guard, flushed, equals the display escape; splits equal one write.

    The display comparison covers strings without newline, tab or
    carriage return, which the guard keeps structural while the
    display escape shows as literals. Split equality covers every
    string, including those. Random cases use a fixed seed.
    """
    import random

    from dataprune.core.text import display_text

    for text in _FUZZ_CORPUS:
        whole = _guard_output(text, [text])
        if "\n" not in text and "\t" not in text and "\r" not in text:
            assert whole == display_text(text)
        for chunks in _splits(text):
            assert _guard_output(text, chunks) == whole
    rng = random.Random(20261201)
    for _ in range(3000):
        text = "".join(rng.choice(_FUZZ_CORPUS) for _ in range(rng.randint(1, 4)))
        points = sorted(rng.sample(range(len(text) + 1), min(3, len(text) + 1)))
        chunks = [text[a:b] for a, b in zip([0, *points], [*points, len(text)])]
        whole = _guard_output(text, [text])
        assert _guard_output(text, chunks) == whole
        if "\n" not in text and "\t" not in text and "\r" not in text:
            assert whole == display_text(text)


def test_cli_main_restores_streams_after_call(capsys):
    """An in-process call leaves the host's streams as they were.

    The guard covers the invocation; afterwards the original
    streams are back and a raw write passes unescaped.
    """
    import sys

    before_out, before_err = sys.stdout, sys.stderr
    try:
        cli.main(["list-adapters"], standalone_mode=False)
        assert sys.stdout is before_out
        assert sys.stderr is before_err
        sys.stdout.write("\x1b[31mx")
        out, _ = capsys.readouterr()
        assert "\x1b[31mx" in out
    finally:
        sys.stdout = before_out
        sys.stderr = before_err


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["list-adapters", "--bad-flag"], "usage"),
        (["scan", "--config", "/nonexistent.yml"], "exit"),
    ],
)
def test_cli_main_restores_streams_on_failure(capsys, argv, expected):
    """A failing in-process call still leaves the streams as they were."""
    import sys

    import click

    before_out, before_err = sys.stdout, sys.stderr
    try:
        if expected == "exit":
            with pytest.raises(SystemExit) as exc_info:
                cli.main(argv, standalone_mode=False)
            assert exc_info.value.code == 2
        else:
            with pytest.raises(click.UsageError):
                cli.main(argv, standalone_mode=False)
        assert sys.stdout is before_out
        assert sys.stderr is before_err
    finally:
        sys.stdout = before_out
        sys.stderr = before_err


def test_permanent_install_survives_cli_main():
    """A guard installed before the call is still installed after it.

    The entry point installs permanently; the group callback's
    token is then a no-op, so the real CLI is unchanged.
    """
    import sys

    before_out, before_err = sys.stdout, sys.stderr
    try:
        install_output_guard()
        guard_out, guard_err = sys.stdout, sys.stderr
        assert isinstance(guard_out, _GuardedStream)
        assert isinstance(guard_err, _GuardedStream)
        cli.main(["list-adapters"], standalone_mode=False)
        assert sys.stdout is guard_out
        assert sys.stderr is guard_err
    finally:
        sys.stdout = before_out
        sys.stderr = before_err


def test_restore_leaves_a_swapped_stream_alone(monkeypatch):
    """A stream swapped during the call keeps its replacement."""
    import sys

    out, err = _Inner(), _Inner()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    token = install_output_guard()
    swapped = _Inner()
    monkeypatch.setattr(sys, "stdout", swapped)
    token.restore()
    assert sys.stdout is swapped
    assert sys.stderr is err


def test_restore_flushes_a_pending_tail_first(monkeypatch):
    """Restore writes a split-sequence tail before putting streams back."""
    import sys

    out, err = _Inner(), _Inner()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    token = install_output_guard()
    sys.stdout.write("a\r")
    assert out.getvalue() == "a"
    token.restore()
    assert out.getvalue() == "a\\r"
    assert sys.stdout is out
    assert sys.stderr is err


def test_restore_is_idempotent(monkeypatch):
    """A second restore changes nothing."""
    import sys

    out, err = _Inner(), _Inner()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    token = install_output_guard()
    token.restore()
    assert sys.stdout is out
    assert sys.stderr is err
    token.restore()
    assert sys.stdout is out
    assert sys.stderr is err


def test_restore_returns_none_streams_to_none(monkeypatch):
    """Streams that were None at install are None again after restore."""
    import sys

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    token = install_output_guard()
    assert isinstance(sys.stdout, _GuardedStream)
    assert isinstance(sys.stderr, _GuardedStream)
    token.restore()
    assert sys.stdout is None
    assert sys.stderr is None


def test_second_install_token_restores_nothing(monkeypatch):
    """A token from an already-guarded install is a no-op."""
    import sys

    out, err = _Inner(), _Inner()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    first = install_output_guard()
    guard_out, guard_err = sys.stdout, sys.stderr
    second = install_output_guard()
    second.restore()
    assert sys.stdout is guard_out
    assert sys.stderr is guard_err
    first.restore()
    assert sys.stdout is out
    assert sys.stderr is err


_HOSTILE_MESSAGE = "raw \x1b[31mRED\x07 tail"


@pytest.fixture
def raising_command():
    """Register throwaway ``cli`` subcommands that raise; removed afterwards."""
    import click

    added: list[str] = []

    def _add(name: str, error: BaseException) -> None:
        @click.command(name=name)
        def _command() -> None:
            raise error

        cli.add_command(_command)
        added.append(name)

    yield _add
    for name in added:
        cli.commands.pop(name, None)


def test_in_process_click_exception_text_is_escaped(capsys, raising_command):
    """Click's standalone error print runs under the guard in-process.

    ``ClickException.show()`` prints after the group context closes,
    so the guard must cover the whole Click run, not the context:
    the message reaches stderr escaped, and the streams come back.
    """
    import sys

    import click

    raising_command("x-hostile-error", click.ClickException(_HOSTILE_MESSAGE))
    before_out, before_err = sys.stdout, sys.stderr
    try:
        with pytest.raises(SystemExit) as exc_info:
            cli.main(["x-hostile-error"], standalone_mode=True)
        assert exc_info.value.code == 1
        assert sys.stdout is before_out
        assert sys.stderr is before_err
    finally:
        sys.stdout = before_out
        sys.stderr = before_err
    _, err = capsys.readouterr()
    assert "RED\\u0007 tail" in err
    assert "\x07" not in err


def test_cli_runner_click_exception_text_is_escaped(cli_runner, raising_command):
    """Under CliRunner the standalone error print is escaped, as in the real CLI."""
    import click
    from outcomes import assert_refused

    raising_command("x-hostile-error", click.ClickException(_HOSTILE_MESSAGE))
    result = cli_runner.invoke(cli, ["x-hostile-error"])
    assert_refused(result, code=1, message="RED\\u0007 tail")
    assert "\x07" not in result.stderr


def test_in_process_abort_prints_under_the_guard(capsys, monkeypatch, raising_command):
    """Click prints "Aborted!" while the guard is installed; the streams come back after."""
    import sys

    import click
    import click.core

    guarded_at_echo: list[bool] = []
    real_echo = click.core.echo

    def _recording_echo(*args, **kwargs):
        guarded_at_echo.append(isinstance(sys.stderr, _GuardedStream))
        return real_echo(*args, **kwargs)

    monkeypatch.setattr(click.core, "echo", _recording_echo)
    raising_command("x-abort", click.Abort())
    before_out, before_err = sys.stdout, sys.stderr
    try:
        with pytest.raises(SystemExit) as exc_info:
            cli.main(["x-abort"], standalone_mode=True)
        assert exc_info.value.code == 1
        assert sys.stdout is before_out
        assert sys.stderr is before_err
    finally:
        sys.stdout = before_out
        sys.stderr = before_err
    _, err = capsys.readouterr()
    assert "Aborted!" in err
    assert guarded_at_echo
    assert all(guarded_at_echo)
