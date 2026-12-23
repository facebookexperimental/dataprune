# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Output-guard bypass rule: every raw stream write must go through the guard.

``os.write`` is allowed only in the two sanctioned exact writers
(``cli/output.py: exact`` owns the guard bypass, and the emit
deadline writer in ``cli/commands/emit.py`` writes validated lines
straight to the fd); raw fds, ``sys.__stdout__``, a second
``Console`` and ``rich.print`` are banned everywhere in ``src``.
The same ban covers the indirect forms: ``open()`` on an fd
expression, ``os.fdopen`` (except the atomic temp-file writers in
``storage/keep_alive/json_file.py`` and ``core/file_output.py``,
whose fds are fresh temp files, never streams),
``from os import write`` and ``import os as o``,
any use of ``sys.__stdout__``/``sys.__stderr__`` (read, passed,
or assigned, not only called), ``io.open``/``io.FileIO`` on an fd,
``rich.markup.render`` and ``Text.from_ansi``. Assignment aliases of any
of these (``w = os.write``, ``p = sys.__stdout__.write``) are tracked
to their calls, including through module and stream aliases.
"""

from __future__ import annotations

import ast
from pathlib import Path

from helpers import TESTS_DIR

REPO_ROOT = TESTS_DIR.parent
SRC_ROOT = REPO_ROOT / "src" / "dataprune"

# Files allowed to call os.write: the guard's exact writer and the
# emit fd writer, both writing validated exact lines only.
OS_WRITE_ALLOWED = {
    SRC_ROOT / "cli" / "output.py",
    SRC_ROOT / "cli" / "commands" / "emit.py",
}

# Files allowed to call os.fdopen: the atomic temp-file writers, whose
# fds name fresh temp files, never streams.
FDOPEN_ALLOWED = {
    SRC_ROOT / "storage" / "keep_alive" / "json_file.py",
    SRC_ROOT / "core" / "file_output.py",
}


def _rich_names(tree: ast.Module) -> set[str]:
    """Names bound by imports of rich markup/ansi helpers in one module."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("rich.markup", "rich.text"):
            for alias in node.names:
                if alias.name in ("render", "from_ansi"):
                    names.add(alias.asname or alias.name)
    return names


def _module_aliases(tree: ast.Module, module: str) -> set[str]:
    """Names bound by ``import <module>``, plain or aliased, in one module."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == module:
                    names.add(alias.asname or alias.name)
    return names


def _from_imports(tree: ast.Module, module: str, wanted: set[str]) -> set[str]:
    """Names bound by ``from <module> import <wanted>`` in one module."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == module:
            for alias in node.names:
                if alias.name in wanted:
                    names.add(alias.asname or alias.name)
    return names


def _from_import_map(tree: ast.Module, module: str, wanted: set[str]) -> dict[str, str]:
    """Local name -> imported name for ``from <module> import <wanted>``."""
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == module:
            for alias in node.names:
                if alias.name in wanted:
                    names[alias.asname or alias.name] = alias.name
    return names


def _assignment_bindings(node: ast.AST) -> list[tuple[str, ast.AST]]:
    """(name, value) pairs bound by an assignment node, if any."""
    if isinstance(node, ast.AnnAssign) and node.value is not None:
        target = node.target
        if isinstance(target, ast.Name):
            return [(target.id, node.value)]
        return []
    if not isinstance(node, ast.Assign):
        return []
    bindings: list[tuple[str, ast.AST]] = []
    for target in node.targets:
        if isinstance(target, ast.Name):
            bindings.append((target.id, node.value))
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(
            node.value, (ast.Tuple, ast.List)
        ):
            for element, value in zip(target.elts, node.value.elts):
                if isinstance(element, ast.Name):
                    bindings.append((element.id, value))
    return bindings


def _alias_kind(
    value: ast.AST,
    os_names: set[str],
    sys_names: set[str],
    io_names: set[str],
    os_write_names: set[str],
    os_fdopen_names: set[str],
    io_from: dict[str, str],
    rich_names: set[str],
    sys_stream_names: set[str],
    markup_names: set[str],
    aliases: dict[str, str],
) -> str | None:
    """The guarded kind of ``value``, or None when it is not guarded."""
    if isinstance(value, ast.Name):
        if value.id in aliases:
            return aliases[value.id]
        if value.id in os_write_names:
            return "os_write"
        if value.id in os_fdopen_names:
            return "os_fdopen"
        if value.id in io_from:
            return "io_open" if io_from[value.id] == "open" else "io_fileio"
        if value.id in rich_names:
            return "rich_parse"
        if value.id in sys_stream_names:
            return "stream"
        if value.id in os_names:
            return "module_os"
        if value.id in sys_names:
            return "module_sys"
        if value.id in io_names:
            return "module_io"
        if value.id in markup_names:
            return "markup_module"
        if value.id == "open":
            return "open_builtin"
        return None
    if isinstance(value, ast.Attribute):
        base = value.value
        base_kind = (
            _alias_kind(
                base,
                os_names,
                sys_names,
                io_names,
                os_write_names,
                os_fdopen_names,
                io_from,
                rich_names,
                sys_stream_names,
                markup_names,
                aliases,
            )
            if isinstance(base, (ast.Name, ast.Attribute))
            else None
        )
        base_id = base.id if isinstance(base, ast.Name) else None
        if value.attr in ("__stdout__", "__stderr__") and (
            base_id in sys_names or base_kind == "module_sys"
        ):
            return "stream"
        if value.attr == "write" and (base_id in os_names or base_kind == "module_os"):
            return "os_write"
        if value.attr == "fdopen" and (base_id in os_names or base_kind == "module_os"):
            return "os_fdopen"
        if value.attr == "open" and (base_id in io_names or base_kind == "module_io"):
            return "io_open"
        if value.attr == "FileIO" and (base_id in io_names or base_kind == "module_io"):
            return "io_fileio"
        if value.attr == "write" and base_kind == "stream":
            return "stream_write"
        if value.attr == "markup" and (base_id == "rich" or base_id in markup_names):
            return "markup_module"
        if value.attr == "from_ansi":
            return "rich_parse"
        if value.attr == "render" and _in_markup_chain(value, markup_names):
            return "rich_parse"
        return None
    return None


def _collect_aliases(
    tree: ast.Module,
    os_names: set[str],
    sys_names: set[str],
    io_names: set[str],
    os_write_names: set[str],
    os_fdopen_names: set[str],
    io_from: dict[str, str],
    rich_names: set[str],
    sys_stream_names: set[str],
    markup_names: set[str],
) -> dict[str, str]:
    """Names bound by assignment to guarded values, resolved to a fixpoint.

    Chained aliases (``x = w`` after ``w = os.write``) resolve in later
    passes. A name keeps the first kind it is bound to: rebinding is
    judged conservatively, as the rule is a guard, not a data-flow proof.
    """
    aliases: dict[str, str] = {}
    bindings = [binding for node in ast.walk(tree) for binding in _assignment_bindings(node)]
    for _ in range(len(bindings) + 1):
        changed = False
        for name, value in bindings:
            if name in aliases:
                continue
            kind = _alias_kind(
                value,
                os_names,
                sys_names,
                io_names,
                os_write_names,
                os_fdopen_names,
                io_from,
                rich_names,
                sys_stream_names,
                markup_names,
                aliases,
            )
            if kind is not None:
                aliases[name] = kind
                changed = True
        if not changed:
            break
    return aliases


def _is_fd_expr(node: ast.AST) -> bool:
    """Whether ``node`` names a file descriptor rather than a path."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, int)
    if isinstance(node, ast.Name):
        return node.id == "fd" or node.id.endswith("_fd")
    if isinstance(node, ast.Attribute):
        return node.attr == "fileno"
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute):
            return func.attr == "fileno"
        return isinstance(func, ast.Name) and func.id == "fileno"
    return False


def check_source(source: str, filename: str) -> list[str]:
    """Guard-bypass problems in one source file, as (file:line message) strings."""
    tree = ast.parse(source)
    problems: list[str] = []
    rich_names = _rich_names(tree)
    os_names = _module_aliases(tree, "os")
    sys_names = _module_aliases(tree, "sys")
    sys_stream_names = _from_imports(tree, "sys", {"__stdout__", "__stderr__"})
    io_names = _module_aliases(tree, "io")
    io_from = _from_import_map(tree, "io", {"open", "FileIO"})
    io_from_names = set(io_from)
    os_from = _from_import_map(tree, "os", {"write", "fdopen"})
    os_write_names = {name for name, src in os_from.items() if src == "write"}
    os_fdopen_names = {name for name, src in os_from.items() if src == "fdopen"}
    markup_names = _module_aliases(tree, "rich.markup") | _from_imports(tree, "rich", {"markup"})
    aliases = _collect_aliases(
        tree,
        os_names,
        sys_names,
        io_names,
        os_write_names,
        os_fdopen_names,
        io_from,
        rich_names,
        sys_stream_names,
        markup_names,
    )
    # Assignment aliases join the import-bound name sets, so the
    # existing call checks judge a call through an alias like a
    # call through the original.
    os_names |= {name for name, kind in aliases.items() if kind == "module_os"}
    sys_names |= {name for name, kind in aliases.items() if kind == "module_sys"}
    io_names |= {name for name, kind in aliases.items() if kind == "module_io"}
    sys_stream_names |= {name for name, kind in aliases.items() if kind == "stream"}
    os_write_names |= {name for name, kind in aliases.items() if kind == "os_write"}
    os_fdopen_names |= {name for name, kind in aliases.items() if kind == "os_fdopen"}
    io_from_names |= {name for name, kind in aliases.items() if kind in ("io_open", "io_fileio")}
    rich_names |= {name for name, kind in aliases.items() if kind == "rich_parse"}
    markup_names |= {name for name, kind in aliases.items() if kind == "markup_module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            # The real streams, in any context: read, passed as an
            # argument, assigned to, or called. An attribute access on
            # a stream imported from sys counts the same way.
            if node.attr in ("__stdout__", "__stderr__") and (
                isinstance(node.value, ast.Name) and node.value.id in sys_names
            ):
                problems.append(f"{filename}:{node.lineno} {node.attr} bypasses the guard")
            elif isinstance(node.value, ast.Name) and node.value.id in sys_stream_names:
                problems.append(f"{filename}:{node.lineno} sys stream bypasses the guard")
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if func.value.id in os_names and func.attr == "write":
                if Path(filename) not in OS_WRITE_ALLOWED:
                    problems.append(f"{filename}:{node.lineno} os.write outside the exact writers")
            elif func.value.id in os_names and func.attr == "fdopen":
                if Path(filename) not in FDOPEN_ALLOWED:
                    problems.append(f"{filename}:{node.lineno} os.fdopen bypasses the guard")
            elif func.value.id == "rich" and func.attr == "print":
                problems.append(f"{filename}:{node.lineno} rich.print bypasses the guard")
            if func.attr == "render" and _in_markup_chain(func, markup_names):
                problems.append(f"{filename}:{node.lineno} rich.markup.render parses data")
            if func.attr == "from_ansi":
                problems.append(f"{filename}:{node.lineno} Text.from_ansi parses data")
            if (
                func.attr in ("open", "FileIO")
                and func.value.id in io_names
                and node.args
                and _is_fd_expr(node.args[0])
            ):
                problems.append(
                    f"{filename}:{node.lineno} io.{func.attr}() on an fd bypasses the guard"
                )
        elif (
            isinstance(func, ast.Attribute)
            and func.attr == "render"
            and _in_markup_chain(func, markup_names)
        ):
            problems.append(f"{filename}:{node.lineno} rich.markup.render parses data")
        elif isinstance(func, ast.Name) and func.id in rich_names:
            problems.append(f"{filename}:{node.lineno} {func.id} parses data")
        elif isinstance(func, ast.Name) and func.id in os_write_names:
            if Path(filename) not in OS_WRITE_ALLOWED:
                problems.append(f"{filename}:{node.lineno} os.write outside the exact writers")
        elif isinstance(func, ast.Name) and func.id in os_fdopen_names:
            if Path(filename) not in FDOPEN_ALLOWED:
                problems.append(f"{filename}:{node.lineno} os.fdopen bypasses the guard")
        elif isinstance(func, ast.Name) and func.id in io_from_names:
            if node.args and _is_fd_expr(node.args[0]):
                label = {"io_open": "io.open", "io_fileio": "io.FileIO"}.get(
                    aliases.get(func.id, ""), f"io.{func.id}"
                )
                problems.append(f"{filename}:{node.lineno} {label}() on an fd bypasses the guard")
        elif isinstance(func, ast.Name) and (
            func.id == "open" or aliases.get(func.id) == "open_builtin"
        ):
            if node.args and _is_fd_expr(node.args[0]):
                problems.append(f"{filename}:{node.lineno} open() on an fd bypasses the guard")
        elif isinstance(func, ast.Name) and aliases.get(func.id) == "stream_write":
            problems.append(f"{filename}:{node.lineno} sys stream bypasses the guard")
        if (
            (isinstance(func, ast.Name) and func.id == "Console")
            or (isinstance(func, ast.Attribute) and func.attr == "Console")
        ) and Path(filename) != SRC_ROOT / "cli" / "output.py":
            problems.append(f"{filename}:{node.lineno} Console( outside cli/output.py")
    return problems


def _in_markup_chain(func: ast.Attribute, markup_names: set[str] | None = None) -> bool:
    """Whether an attribute chain names the rich.markup module."""
    chain: ast.AST = func
    while isinstance(chain, ast.Attribute):
        if chain.attr == "markup":
            return True
        chain = chain.value
    names = {"rich", "markup"} | (markup_names or set())
    return isinstance(chain, ast.Name) and chain.id in names


def _is_text_call(node: ast.AST) -> bool:
    """True when ``node`` builds a Text (no markup parsing)."""
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id == "Text":
            return True
        if isinstance(func, ast.Attribute) and func.attr in ("assemble", "from_markup"):
            return isinstance(func.value, ast.Name) and func.value.id == "Text"
    return False


def check_markup(source: str, filename: str) -> list[str]:
    """Markup-rule problems in one source file."""
    tree = ast.parse(source)
    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        for kw in node.keywords:
            if kw.arg == "markup" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                problems.append(f"{filename}:{node.lineno} markup=True re-enables parsing")
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "from_markup"
            and node.args
            and not isinstance(node.args[0], ast.Constant)
        ):
            problems.append(
                f"{filename}:{node.lineno} Text.from_markup with a non-literal parses data"
            )
        is_panel = (
            isinstance(func, ast.Name)
            and func.id == "Panel"
            or (isinstance(func, ast.Attribute) and func.attr in ("Panel", "fit"))
        )
        if is_panel:
            for kw in node.keywords:
                if kw.arg in ("title", "subtitle") and not (
                    isinstance(kw.value, ast.Constant) or _is_text_call(kw.value)
                ):
                    problems.append(
                        f"{filename}:{node.lineno} Panel {kw.arg} is not a literal or Text"
                    )
        if isinstance(func, ast.Name) and func.id == "Spinner":
            for kw in node.keywords:
                if kw.arg == "text" and not (
                    isinstance(kw.value, ast.Constant) or _is_text_call(kw.value)
                ):
                    problems.append(
                        f"{filename}:{node.lineno} Spinner text is not a literal or Text"
                    )
        if (
            isinstance(func, ast.Name)
            and func.id == "TextColumn"
            and node.args
            and not isinstance(node.args[0], ast.Constant)
        ):
            problems.append(f"{filename}:{node.lineno} TextColumn format is not a literal")
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "status"
            and node.args
            and not (isinstance(node.args[0], ast.Constant) or _is_text_call(node.args[0]))
        ):
            problems.append(
                f"{filename}:{node.lineno} console.status text is not a literal or Text"
            )
    return problems


def test_no_guard_bypass_in_source():
    """The product tree contains no guard bypass."""
    problems: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        problems += check_source(path.read_text(), str(path))
    assert problems == []


def test_no_markup_parsing_of_data_in_source():
    """The product tree parses markup only from literal constants."""
    problems: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        problems += check_markup(path.read_text(), str(path))
    assert problems == []


def test_guard_bans_os_write(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text("import os\nos.write(1, b'x')\n")
    assert check_source(probe.read_text(), str(probe)) == [
        f"{probe}:2 os.write outside the exact writers"
    ]


def test_guard_allows_os_write_in_exact_writers():
    for allowed in OS_WRITE_ALLOWED:
        assert check_source("import os\nos.write(1, b'x')\n", str(allowed)) == []


def test_markup_rules_catch_non_literal_titles_and_formats(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text(
        "from rich.text import Text\n"
        "from rich.panel import Panel\n"
        "from rich.spinner import Spinner\n"
        "from rich.progress import TextColumn\n"
        "name = 'x'\n"
        "console.print('a', markup=True)\n"
        "Text.from_markup(name)\n"
        "Panel(Text('ok'), title=name)\n"
        "Spinner('dots', text=name)\n"
        "TextColumn(name)\n"
        "console.status(name)\n"
    )
    problems = check_markup(probe.read_text(), str(probe))
    assert len(problems) == 6


def test_markup_rules_allow_literals_and_text(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text(
        "from rich.text import Text\n"
        "from rich.panel import Panel\n"
        "from rich.progress import TextColumn\n"
        "Text.from_markup('[bold]ok[/bold]')\n"
        "Panel(Text('ok'), title=Text('T'), subtitle='S')\n"
        "TextColumn('[progress.description]')\n"
        "console.status('working')\n"
    )
    assert check_markup(probe.read_text(), str(probe)) == []


def test_guard_bans_raw_fds_and_console(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import os, sys\n"
        "os.fdopen(1)\n"
        "sys.__stdout__.write('x')\n"
        "open(1, 'w')\n"
        "from rich.console import Console\n"
        "Console()\n"
        "import rich\n"
        "rich.print('x')\n"
    )
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 5


def test_guard_bans_extended_bypasses(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import os, sys\n"
        "from os import write\n"
        "from rich.markup import render\n"
        "from rich.text import Text\n"
        "open(sys.stdout.fileno())\n"
        "fd = 3\n"
        "open(fd)\n"
        "os.fdopen(3, 'r')\n"
        "write(1, b'x')\n"
        "sys.__stdout__ = sys.stdout\n"
        "sys.__stderr__ = sys.stderr\n"
        "render('[bold]x[/bold]')\n"
        "Text.from_ansi('x')\n"
        "import rich.markup\n"
        "rich.markup.render('[bold]x[/bold]')\n"
    )
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 9, problems


def test_guard_allows_fdopen_in_temp_file_writer():
    probe = str(SRC_ROOT / "storage" / "keep_alive" / "json_file.py")
    assert check_source("import os\nos.fdopen(3, 'w')\n", probe) == []


def test_guard_bans_aliased_os_write(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text("import os as o\no.write(1, b'x')\n")
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 1, problems
    assert "os.write" in problems[0]


def test_guard_bans_stdout_stderr_references_in_any_context(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import sys\n"
        "import sys as s\n"
        "out = sys.__stdout__\n"
        "print(x, file=sys.__stderr__)\n"
        "s.__stderr__.write('x')\n"
    )
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 3, problems


def test_guard_bans_io_fd_opens(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import io\nfrom io import FileIO\nio.open(1, 'w')\nio.FileIO(1, 'w')\nFileIO(2)\n"
    )
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 3, problems


def test_guard_allows_io_path_opens(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import io\n"
        "from io import FileIO\n"
        "io.open(path)\n"
        "io.FileIO(path)\n"
        "FileIO(path)\n"
        "open(path)\n"
    )
    assert check_source(probe.read_text(), str(probe)) == []


def test_guard_allows_path_opens_and_plain_text(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text(
        "from pathlib import Path\n"
        "from rich.text import Text\n"
        "open(path)\n"
        "open(Path('x'))\n"
        "open('f.txt', 'w')\n"
        "Text('x')\n"
    )
    assert check_source(probe.read_text(), str(probe)) == []


def test_guard_bans_assigned_os_write_alias(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text("import os\nw = os.write\nw(1, b'x')\n")
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 1, problems
    assert "os.write" in problems[0]


def test_guard_bans_assigned_stream_write_alias(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text("import sys\np = sys.__stdout__.write\np('x')\n")
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 2, problems
    assert all("sys stream" in problem or "__stdout__" in problem for problem in problems)


def test_guard_bans_assigned_os_fdopen_alias(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text("import os\nf = os.fdopen\nf(1)\n")
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 1, problems
    assert "os.fdopen" in problems[0]


def test_guard_bans_os_write_through_module_alias(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text("import os\no = os\no.write(1, b'x')\n")
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 1, problems
    assert "os.write" in problems[0]


def test_guard_bans_stream_through_module_alias(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text("import sys\ns = sys\ns.__stdout__.write('x')\n")
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 1, problems
    assert "__stdout__" in problems[0]


def test_guard_bans_write_through_stream_alias(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text("import sys\nstream = sys.__stdout__\nstream.write('x')\n")
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 2, problems
    assert all("bypasses the guard" in problem for problem in problems)


def test_guard_bans_assigned_render_alias(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text("from rich.markup import render\nr = render\nr('[bold]x[/bold]')\n")
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 1, problems
    assert "parses data" in problems[0]


def test_guard_bans_assigned_builtin_open_alias(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text("op = open\nop(1)\n")
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 1, problems
    assert "open() on an fd" in problems[0]


def test_guard_bans_assigned_io_open_alias(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text("import io\nioopen = io.open\nioopen(1)\n")
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 1, problems
    assert "io.open() on an fd" in problems[0]


def test_guard_bans_alias_of_imported_os_write(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text("from os import write\nw2 = write\nw2(1, b'x')\n")
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 1, problems
    assert "os.write" in problems[0]


def test_guard_bans_chained_write_alias(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text("import os\nw = os.write\nx = w\nx(1, b'x')\n")
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 1, problems
    assert "os.write" in problems[0]


def test_guard_bans_render_through_markup_module_alias(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text("import rich.markup as mu\nmu.render('[bold]x[/bold]')\n")
    problems = check_source(probe.read_text(), str(probe))
    assert len(problems) == 1, problems
    assert "rich.markup.render" in problems[0]


def test_guard_allows_alias_to_path_open(tmp_path: Path):
    probe = tmp_path / "probe.py"
    probe.write_text("op = open\nop(path)\n")
    assert check_source(probe.read_text(), str(probe)) == []
