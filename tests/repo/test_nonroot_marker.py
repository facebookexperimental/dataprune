# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Guard: a permission-fault test says it needs a non-root user.

Root bypasses file permission bits, so a test that makes a path
unreadable or unwritable, or a directory unsearchable, cannot set up
its fault as root. Such a test carries ``requires_nonroot`` (on the
test, its class or module, or the one parameter that needs it), and
the root conftest skips it when the effective user is root. This
guard scans the Python files under ``tests/`` for ``chmod`` calls,
in test bodies and in the same-file helpers and fixtures they reach,
so a new permission fault cannot land unmarked.

Literal modes and ``stat`` constant expressions are evaluated. A
restrictive mode, or one that cannot be resolved statically, needs
the marker or an inline ``# nonroot: not required (<reason>)``
comment on the call: the exemption for a test that passes as root
because it pins a success, or a mode that always keeps owner
access. There is no allowlist. A directory is one the code
shows as one: a ``mkdir`` target, ``tmp_path``, a ``.parent``,
or a name that says ``dir`` or ``directory``; an ordinary file mode
such as 0o644 has no execute bit and is not a fault.

The static check is a tripwire, and the suite run as root in CI is
the ground truth: a parameter marked instead of the one that chmods,
or a fault built some other way, fails there. A permission-fault
helper no test in its file reaches fails here, so a helper stays
beside the tests it serves or this check grows to follow it.
"""

from __future__ import annotations

import ast
import importlib.util
import re
from dataclasses import dataclass, field
from pathlib import Path

from helpers import TESTS_DIR

_ADVICE = "mark the test (or the parameter that chmods) requires_nonroot"
_INLINE = re.compile(r"#\s*nonroot:\s*not required\s*\(([^)]*)\)")
_DIRECTORY_NAME = re.compile(r"(?:^|_)(?:dir|directory)(?:_|$)")
_OWNER_READ = 0o400
_OWNER_WRITE = 0o200
_OWNER_SEARCH = 0o100
_STAT_CONSTANTS = {
    "S_ISUID": 0o4000,
    "S_ISGID": 0o2000,
    "S_ISVTX": 0o1000,
    "S_IRWXU": 0o700,
    "S_IRUSR": 0o400,
    "S_IREAD": 0o400,
    "S_IWUSR": 0o200,
    "S_IWRITE": 0o200,
    "S_IXUSR": 0o100,
    "S_IEXEC": 0o100,
    "S_IRWXG": 0o070,
    "S_IRGRP": 0o040,
    "S_IWGRP": 0o020,
    "S_IXGRP": 0o010,
    "S_IRWXO": 0o007,
    "S_IROTH": 0o004,
    "S_IWOTH": 0o002,
    "S_IXOTH": 0o001,
}
_BINARY_OPS = {
    ast.BitOr: lambda left, right: left | right,
    ast.BitAnd: lambda left, right: left & right,
    ast.BitXor: lambda left, right: left ^ right,
    ast.Add: lambda left, right: left + right,
    ast.Sub: lambda left, right: left - right,
}


@dataclass
class _Unit:
    """One function in a file, with the chmod sites that need the marker."""

    name: str
    display: str
    node: ast.FunctionDef | ast.AsyncFunctionDef
    marked: bool
    is_test: bool
    fixture_name: str | None
    sites: list[tuple[int, str]] = field(default_factory=list)


def _mode_value(node: ast.expr) -> int | None:
    """A literal or ``stat`` constant mode, or None when not static."""
    if isinstance(node, ast.Constant):
        return (
            node.value if isinstance(node.value, int) and not isinstance(node.value, bool) else None
        )
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return _STAT_CONSTANTS.get(node.attr) if node.value.id == "stat" else None
    if isinstance(node, ast.Name):
        return _STAT_CONSTANTS.get(node.id)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _mode_value(node.left), _mode_value(node.right)
        if left is not None and right is not None:
            return _BINARY_OPS[type(node.op)](left, right)
        return None
    if isinstance(node, ast.UnaryOp):
        value = _mode_value(node.operand)
        if value is None:
            return None
        if isinstance(node.op, ast.Invert):
            return ~value
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return value
    return None


def _chmod_parts(node: ast.AST) -> tuple[ast.expr | None, ast.expr] | None:
    """(target, mode) of an ``os.chmod`` or ``Path.chmod`` call, or None."""
    if not isinstance(node, ast.Call):
        return None
    if isinstance(node.func, ast.Attribute) and node.func.attr == "chmod":
        target: ast.expr | None = node.func.value
    elif isinstance(node.func, ast.Name) and node.func.id == "chmod":
        target = None
    else:
        return None
    mode = next((keyword.value for keyword in node.keywords if keyword.arg == "mode"), None)
    if len(node.args) >= 2:
        # os.chmod(path, mode), and the unbound Path.chmod(path, mode).
        return node.args[0], mode if mode is not None else node.args[1]
    if mode is not None:
        return node.args[0] if node.args else target, mode
    return (target, node.args[0]) if node.args else None


def _directory_targets(node: ast.AST) -> set[str]:
    """Expressions the function creates as directories, as source text."""
    targets, files = set(), set()
    for child in ast.walk(node):
        if not isinstance(child, ast.Call) or not isinstance(child.func, ast.Attribute):
            continue
        if child.func.attr in ("mkdir", "makedirs"):
            # Path.mkdir() creates its receiver; os.mkdir(path) its argument.
            targets.add(ast.unparse(child.args[0] if child.args else child.func.value))
        elif child.func.attr in ("write_text", "write_bytes", "touch"):
            files.add(ast.unparse(child.func.value))
    # One name reused as a file in one branch and a directory in
    # another is neither, statically: its read and write bits decide.
    return targets - files


def _is_directory(target: ast.expr | None, created: set[str]) -> bool:
    """True when the chmod target is shown to be a directory."""
    if target is None:
        return False
    if ast.unparse(target) in created:
        return True
    if isinstance(target, ast.Attribute):
        return target.attr == "parent" or bool(_DIRECTORY_NAME.search(target.attr))
    if isinstance(target, ast.Name):
        return target.id == "tmp_path" or bool(_DIRECTORY_NAME.search(target.id))
    return False


def _chmod_sites(node: ast.AST, lines: list[str]) -> list[tuple[int, str]]:
    """Chmod sites under one node that need the marker, as (line, detail)."""
    created = _directory_targets(node)
    sites = []
    for child in ast.walk(node):
        parts = _chmod_parts(child)
        if parts is None:
            continue
        target, mode_node = parts
        call_text = "\n".join(lines[child.lineno - 1 : child.end_lineno])
        inline = _INLINE.search(call_text)
        if inline is not None and inline.group(1).strip():
            continue
        mode = _mode_value(mode_node)
        if mode is None:
            sites.append((child.lineno, "chmod mode cannot be resolved statically"))
            continue
        mode &= 0o7777
        removed = []
        if not mode & _OWNER_READ:
            removed.append("owner read")
        if not mode & _OWNER_WRITE:
            removed.append("owner write")
        if not mode & _OWNER_SEARCH and _is_directory(target, created):
            removed.append("directory search")
        if removed:
            sites.append((child.lineno, f"chmod mode {mode:#o} removes {', '.join(removed)}"))
    return sites


def _has_marker(node: ast.AST) -> bool:
    """True when a decorator tree names ``requires_nonroot``."""
    return any(
        isinstance(child, ast.Attribute) and child.attr == "requires_nonroot"
        for child in ast.walk(node)
    )


def _pytestmark_marked(body: list[ast.stmt]) -> bool:
    """True when a ``pytestmark`` assignment carries the marker."""
    for node in body:
        targets = node.targets if isinstance(node, ast.Assign) else []
        if any(isinstance(target, ast.Name) and target.id == "pytestmark" for target in targets):
            return _has_marker(node.value)
    return False


def _fixture_name(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    """The fixture name a function registers, or None when it is no fixture."""
    for decorator in node.decorator_list:
        call = decorator if isinstance(decorator, ast.Call) else None
        base = call.func if call is not None else decorator
        if isinstance(base, ast.Attribute) and base.attr == "fixture":
            if call is not None:
                for keyword in call.keywords:
                    if keyword.arg == "name" and isinstance(keyword.value, ast.Constant):
                        return str(keyword.value.value)
            return node.name
    return None


def _units(tree: ast.Module, lines: list[str]) -> list[_Unit]:
    """Every top-level function and class method in one file."""
    module_marked = _pytestmark_marked(tree.body)
    units = []

    def add(node, display, marked, is_test):
        units.append(
            _Unit(
                name=node.name,
                display=display,
                node=node,
                marked=marked or any(_has_marker(d) for d in node.decorator_list),
                is_test=is_test,
                fixture_name=_fixture_name(node),
                sites=_chmod_sites(node, lines),
            )
        )

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node, node.name, module_marked, node.name.startswith("test_"))
        elif isinstance(node, ast.ClassDef):
            class_marked = module_marked or any(_has_marker(d) for d in node.decorator_list)
            class_marked = class_marked or _pytestmark_marked(node.body)
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    is_test = node.name.startswith("Test") and child.name.startswith("test_")
                    add(child, f"{node.name}::{child.name}", class_marked, is_test)
    return units


def _reached(unit: _Unit, units: list[_Unit]) -> list[_Unit]:
    """One function plus the same-file helpers and fixtures it reaches."""
    by_name: dict[str, list[_Unit]] = {}
    by_fixture: dict[str, list[_Unit]] = {}
    for other in units:
        by_name.setdefault(other.name, []).append(other)
        if other.fixture_name is not None:
            by_fixture.setdefault(other.fixture_name, []).append(other)

    seen: list[_Unit] = []
    pending = [unit]
    while pending:
        current = pending.pop()
        if any(current is known for known in seen):
            continue
        seen.append(current)
        names = set()
        fixtures = {
            argument.arg
            for argument in (
                *current.node.args.posonlyargs,
                *current.node.args.args,
                *current.node.args.kwonlyargs,
            )
        }
        for child in ast.walk(current.node):
            if isinstance(child, ast.Name):
                names.add(child.id)
            if isinstance(child, ast.Call):
                if (
                    isinstance(child.func, ast.Attribute)
                    and isinstance(child.func.value, ast.Name)
                    and child.func.value.id == "self"
                ):
                    names.add(child.func.attr)
                if isinstance(child.func, ast.Attribute) and child.func.attr == "usefixtures":
                    fixtures.update(
                        argument.value
                        for argument in child.args
                        if isinstance(argument, ast.Constant) and isinstance(argument.value, str)
                    )
        for name in names:
            pending.extend(by_name.get(name, []))
        for name in fixtures:
            pending.extend(by_fixture.get(name, []))
    return seen


def _problems(path: Path, label: str) -> list[str]:
    """Unmarked, unexempted permission faults in one file."""
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)
    units = _units(tree, lines)
    problems: list[str] = []
    reached_by_a_test: list[_Unit] = []
    for unit in units:
        if not unit.is_test:
            continue
        reached = _reached(unit, units)
        reached_by_a_test.extend(reached)
        if unit.marked:
            continue
        for other in reached:
            for line, detail in other.sites:
                where = "" if other is unit else f" (in {other.display})"
                problems.append(f"{label}:{line}: {unit.display}: {detail}{where}; {_ADVICE}")
    for unit in units:
        if unit.is_test or any(unit is known for known in reached_by_a_test):
            continue
        for line, detail in unit.sites:
            problems.append(
                f"{label}:{line}: {unit.display}: {detail}, and no test in this file "
                f"reaches it; keep the helper beside its tests, and {_ADVICE}"
            )
    loose: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            loose.extend(
                child
                for child in node.body
                if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            )
        elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            loose.append(node)
    module = ast.Module(body=loose, type_ignores=[])
    for line, detail in _chmod_sites(module, lines):
        problems.append(f"{label}:{line}: module level: {detail}; {_ADVICE}")
    return problems


def check_file(path: Path) -> list[str]:
    """Unmarked permission faults in one file, as ``name:line: detail`` lines."""
    return _problems(path, path.name)


def check_tree(tests_dir: Path) -> list[str]:
    """Unmarked, unexempted permission faults under one tests tree."""
    problems = []
    for path in sorted(tests_dir.rglob("*.py")):
        label = path.relative_to(tests_dir.parent).as_posix()
        problems += _problems(path, label)
    return problems


def test_every_permission_fault_is_marked_or_exempted() -> None:
    """Every Python file under tests/ must pass the non-root guard."""
    assert check_tree(TESTS_DIR) == []


def _write_source(tmp_path: Path, source: str) -> Path:
    sample = tmp_path / "test_sample.py"
    sample.write_text(source, encoding="utf-8")
    return sample


def test_guard_flags_an_unmarked_unreadable_chmod(tmp_path: Path) -> None:
    source = _write_source(
        tmp_path,
        "import os\n\n\ndef test_sample(tmp_path):\n    os.chmod(tmp_path / 'x', 0)\n",
    )
    problems = check_file(source)
    assert len(problems) == 1
    assert "removes owner read, owner write" in problems[0]
    assert "requires_nonroot" in problems[0]


def test_guard_accepts_the_marked_and_inline_reason_forms(tmp_path: Path) -> None:
    source = _write_source(
        tmp_path,
        "import os\n"
        "\n"
        "import pytest\n"
        "\n"
        "\n"
        "@pytest.mark.requires_nonroot\n"
        "def test_marked(tmp_path):\n"
        "    os.chmod(tmp_path / 'x', 0)\n"
        "\n"
        "\n"
        "def test_inline(tmp_path, mode):\n"
        "    os.chmod(tmp_path / 'x', mode)  # nonroot: not required (always 0o600)\n"
        "\n"
        "\n"
        "def test_root_success(tmp_path):\n"
        "    os.chmod(tmp_path / 'x', 0o444)  # nonroot: not required (passes as root)\n",
    )
    assert check_file(source) == []


def test_guard_flags_an_unresolvable_mode_without_a_reason(tmp_path: Path) -> None:
    source = _write_source(
        tmp_path,
        "def test_sample(tmp_path, mode):\n    (tmp_path / 'x').chmod(mode)\n",
    )
    problems = check_file(source)
    assert len(problems) == 1
    assert "cannot be resolved statically" in problems[0]


def test_guard_evaluates_stat_expressions_and_allows_restores(tmp_path: Path) -> None:
    source = _write_source(
        tmp_path,
        "import os\n"
        "import stat\n"
        "\n"
        "\n"
        "def test_read_only(tmp_path):\n"
        "    os.chmod(tmp_path / 'x', stat.S_IRUSR | stat.S_IRGRP)\n"
        "\n"
        "\n"
        "def test_restored(tmp_path):\n"
        "    (tmp_path / 'x').chmod(0o644)\n"
        "    os.chmod(tmp_path / 'y', stat.S_IRUSR | stat.S_IWUSR)\n"
        "    os.chmod(tmp_path / 'z', 0o777 & ~stat.S_IXOTH)\n",
    )
    problems = check_file(source)
    assert len(problems) == 1
    assert "test_read_only" in problems[0] and "owner write" in problems[0]


def test_guard_flags_an_unsearchable_directory_but_not_a_private_file(tmp_path: Path) -> None:
    source = _write_source(
        tmp_path,
        "def test_locked(tmp_path):\n"
        "    locked = tmp_path / 'locked'\n"
        "    locked.mkdir()\n"
        "    locked.chmod(0o600)\n"
        "\n"
        "\n"
        "def test_private(tmp_path):\n"
        "    (tmp_path / 'x').chmod(0o600)\n",
    )
    problems = check_file(source)
    assert len(problems) == 1
    assert "directory search" in problems[0]


def test_guard_follows_helpers_fixtures_and_parameters(tmp_path: Path) -> None:
    source = _write_source(
        tmp_path,
        "import pytest\n"
        "\n"
        "\n"
        "def _lock(path):\n"
        "    path.chmod(0o000)\n"
        "\n"
        "\n"
        "@pytest.fixture\n"
        "def locked_dir(tmp_path):\n"
        "    tmp_path.chmod(0o555)\n"
        "    return tmp_path\n"
        "\n"
        "\n"
        "def test_helper(tmp_path):\n"
        "    _lock(tmp_path / 'x')\n"
        "\n"
        "\n"
        "def test_fixture(locked_dir):\n"
        "    assert locked_dir\n"
        "\n"
        "\n"
        "@pytest.mark.parametrize(\n"
        "    'kind', [pytest.param('locked', marks=pytest.mark.requires_nonroot), 'plain']\n"
        ")\n"
        "def test_parameter(tmp_path, kind):\n"
        "    if kind == 'locked':\n"
        "        _lock(tmp_path / 'x')\n",
    )
    problems = check_file(source)
    assert len(problems) == 2
    assert any("test_helper" in problem and "in _lock" in problem for problem in problems)
    assert any("test_fixture" in problem and "in locked_dir" in problem for problem in problems)


def test_guard_flags_a_helper_no_test_reaches(tmp_path: Path) -> None:
    source = _write_source(tmp_path, "def _lock(path):\n    path.chmod(0)\n")
    problems = check_file(source)
    assert len(problems) == 1
    assert "no test in this file reaches it" in problems[0]


class _Item:
    """A collected test, reduced to its marker and the marks added to it."""

    def __init__(self, marked: bool) -> None:
        self.marked = marked
        self.added: list[object] = []

    def get_closest_marker(self, name: str) -> object | None:
        return object() if self.marked and name == "requires_nonroot" else None

    def add_marker(self, marker: object) -> None:
        self.added.append(marker)


def _conftest_module():
    """`tests/conftest.py` loaded by path, under a unique module name."""
    spec = importlib.util.spec_from_file_location("_nonroot_conftest", TESTS_DIR / "conftest.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_marker_skips_only_marked_tests_as_root(monkeypatch) -> None:
    module = _conftest_module()
    monkeypatch.setattr(module.os, "geteuid", lambda: 0)
    marked, plain = _Item(marked=True), _Item(marked=False)
    module.pytest_collection_modifyitems([marked, plain])
    assert len(marked.added) == 1
    assert marked.added[0].mark.name == "skip"
    assert "non-root" in marked.added[0].mark.kwargs["reason"]
    assert plain.added == []


def test_marker_never_skips_for_a_non_root_user(monkeypatch) -> None:
    module = _conftest_module()
    monkeypatch.setattr(module.os, "geteuid", lambda: 1000)
    marked = _Item(marked=True)
    module.pytest_collection_modifyitems([marked])
    assert marked.added == []


def test_marker_never_skips_without_geteuid(monkeypatch) -> None:
    module = _conftest_module()
    monkeypatch.delattr(module.os, "geteuid", raising=False)
    marked = _Item(marked=True)
    module.pytest_collection_modifyitems([marked])
    assert marked.added == []
