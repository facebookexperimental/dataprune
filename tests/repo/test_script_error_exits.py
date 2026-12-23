# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Release tooling scripts report bad input as ERROR with exit 2.

The license and public-artifact checks run in release gates:
a malformed input is an operator error to name, never a
traceback that reads like a gate failure.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from helpers import TESTS_DIR

SCRIPTS = TESTS_DIR.parent / "scripts"


def _load(name: str):
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_license_check_malformed_exclude_file_exits_2(tmp_path: Path, capsys) -> None:
    module = _load("check_license_headers")
    (tmp_path / ".license-header-exclude").write_text(
        "not a valid exclusion line\n", encoding="utf-8"
    )
    assert module.main(["--root", str(tmp_path)]) == 2
    assert "ERROR:" in capsys.readouterr().out


def test_license_check_missing_root_exits_2(tmp_path: Path, capsys) -> None:
    module = _load("check_license_headers")
    assert module.main(["--root", str(tmp_path / "absent")]) == 2
    assert "ERROR:" in capsys.readouterr().out


def test_artifact_check_corrupt_wheel_exits_2(tmp_path: Path, capsys, monkeypatch) -> None:
    module = _load("check_public_artifact")
    wheel = tmp_path / "demo-0.1-py3-none-any.whl"
    good = tmp_path / "good.whl"
    with zipfile.ZipFile(good, "w") as archive:
        archive.writestr("demo/__init__.py", "")
    raw = bytearray(good.read_bytes())
    raw[-30] ^= 0xFF
    wheel.write_bytes(bytes(raw))
    monkeypatch.setattr("sys.argv", ["check_public_artifact", str(wheel)])
    assert module.main() == 2
    assert "ERROR:" in capsys.readouterr().out


def test_artifact_check_missing_artifact_exits_2(tmp_path: Path, capsys, monkeypatch) -> None:
    module = _load("check_public_artifact")
    monkeypatch.setattr(
        "sys.argv", ["check_public_artifact", str(tmp_path / "absent-0.1-py3-none-any.whl")]
    )
    assert module.main() == 2
    assert "ERROR:" in capsys.readouterr().out


def test_artifact_check_missing_denylist_exits_2(tmp_path: Path, capsys, monkeypatch) -> None:
    module = _load("check_public_artifact")
    monkeypatch.setattr(
        "sys.argv",
        ["check_public_artifact", "--denylist", str(tmp_path / "absent.json"), str(tmp_path)],
    )
    assert module.main() == 2
    assert "ERROR:" in capsys.readouterr().out
