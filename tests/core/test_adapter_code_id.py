# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The adapter code id: plugin code in the fingerprint, unknown refuses."""

from __future__ import annotations

import hashlib
import importlib
import itertools
from pathlib import Path

import pytest

import dataprune
from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.core.runs import (
    _plugin_code_id,
    adapter_code_id,
    compute_evidence_fingerprint,
)

_counter = itertools.count()


def _unique_top(prefix: str) -> str:
    """A top-level package name fresh to this session."""
    return f"{prefix}_{next(_counter)}"


def _class_in(module: str) -> type:
    """An adapter-shaped class living in ``module``."""
    return type("PlugAdapter", (), {"__module__": module})


def _write_plugin(site: Path, top: str, body: str) -> Path:
    """A plugin package under ``site`` with one adapter module."""
    pkg = site / top
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    module_file = pkg / "adapter.py"
    module_file.write_text(body, encoding="utf-8")
    return module_file


def test_builtin_adapters_share_one_id() -> None:
    """Built-ins share one deterministic id: the build covers their code."""
    duckdb = adapter_code_id("duckdb")
    assert duckdb is not None
    assert adapter_code_id("dbt") == duckdb
    assert adapter_code_id("DUCKDB") == duckdb


def test_unregistered_adapter_has_stable_marker() -> None:
    """An unregistered name reuses by name; its marker is stable, never None."""
    first = adapter_code_id("definitely-not-an-adapter-xyz")
    assert first is not None
    assert adapter_code_id("definitely-not-an-adapter-xyz") == first


def test_installed_plugin_in_place_edit_changes_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An in-place edit of an installed plugin changes its id; RECORD is ignored.

    The id hashes the package's files, never the installed RECORD:
    RECORD still carries the old hashes, but the id — and the
    fingerprint — follow the bytes.
    """
    top = _unique_top("recplug")
    site = tmp_path / "site"
    module_file = _write_plugin(site, top, "VALUE = 1\n")
    dist_info = site / "RecPlug-1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: RecPlug\nVersion: 1.0\n", encoding="utf-8"
    )
    (dist_info / "top_level.txt").write_text(f"{top}\n", encoding="utf-8")
    digest = hashlib.sha256(module_file.read_bytes()).hexdigest()
    (dist_info / "RECORD").write_text(
        f"{top}/__init__.py,sha256={'0' * 64},0\n"
        f"{top}/adapter.py,sha256={digest},{module_file.stat().st_size}\n"
        "RecPlug-1.0.dist-info/METADATA,,\n"
        "RecPlug-1.0.dist-info/RECORD,,\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setitem(ADAPTER_REGISTRY, "recplugtest", _class_in(f"{top}.adapter"))
    first = adapter_code_id("recplugtest")
    assert first is not None
    first_fingerprint = compute_evidence_fingerprint(
        adapter="recplugtest", table="t1", adapter_options={}, config_values={}
    )
    module_file.write_text("VALUE = 2\n", encoding="utf-8")
    _plugin_code_id.cache_clear()
    dataprune.build_id.cache_clear()
    assert adapter_code_id("recplugtest") != first
    assert (
        compute_evidence_fingerprint(
            adapter="recplugtest", table="t1", adapter_options={}, config_values={}
        )
        != first_fingerprint
    )


def test_dist_info_without_hashes_hashes_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dist-info without RECORD hashes still identifies the plugin by its files."""
    top = _unique_top("edithashplug")
    site = tmp_path / "site"
    module_file = _write_plugin(site, top, "VALUE = 1\n")
    dist_info = site / "EditPlug-1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: EditPlug\nVersion: 1.0\n", encoding="utf-8"
    )
    (dist_info / "top_level.txt").write_text(f"{top}\n", encoding="utf-8")
    (dist_info / "RECORD").write_text(
        f"{top}/__init__.py,,\n{top}/adapter.py,,\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setitem(ADAPTER_REGISTRY, "edithashtest", _class_in(f"{top}.adapter"))
    first = adapter_code_id("edithashtest")
    assert first is not None
    module_file.write_text("VALUE = 2\n", encoding="utf-8")
    _plugin_code_id.cache_clear()
    dataprune.build_id.cache_clear()
    assert adapter_code_id("edithashtest") != first


def test_plugin_directory_byte_change_changes_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One changed byte in a plugin package changes its id."""
    top = _unique_top("editplug")
    site = tmp_path / "site"
    module_file = _write_plugin(site, top, "class EditPlugAdapter:\n    pass\nVALUE = 1\n")
    monkeypatch.syspath_prepend(str(site))
    module = importlib.import_module(f"{top}.adapter")
    monkeypatch.setitem(ADAPTER_REGISTRY, "editplugtest", module.EditPlugAdapter)
    first = adapter_code_id("editplugtest")
    assert first is not None
    module_file.write_text("class EditPlugAdapter:\n    pass\nVALUE = 2\n", encoding="utf-8")
    _plugin_code_id.cache_clear()
    dataprune.build_id.cache_clear()
    assert adapter_code_id("editplugtest") != first


def test_single_file_plugin_module_hashes_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single-module plugin's id follows its one file."""
    top = _unique_top("fileplug")
    site = tmp_path / "site"
    site.mkdir(parents=True)
    module_file = site / f"{top}.py"
    module_file.write_text("class FilePlugAdapter:\n    pass\nVALUE = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(site))
    module = importlib.import_module(top)
    monkeypatch.setitem(ADAPTER_REGISTRY, "fileplugtest", module.FilePlugAdapter)
    first = adapter_code_id("fileplugtest")
    assert first is not None
    _plugin_code_id.cache_clear()
    assert adapter_code_id("fileplugtest") == first
    module_file.write_text("class FilePlugAdapter:\n    pass\nVALUE = 2\n", encoding="utf-8")
    _plugin_code_id.cache_clear()
    assert adapter_code_id("fileplugtest") != first


def test_unlocatable_plugin_has_no_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """A registered plugin whose code cannot be located has no id."""
    monkeypatch.setitem(
        ADAPTER_REGISTRY, "ghostplugtest", _class_in("no_such_plug_module_xyz.adapter")
    )
    assert adapter_code_id("ghostplugtest") is None


def test_unhashable_plugin_class_gets_a_code_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plugin class with an unhashable metaclass still gets a code id."""
    top = _unique_top("hashlessplug")
    site = tmp_path / "site"
    _write_plugin(site, top, "VALUE = 1\n")
    monkeypatch.syspath_prepend(str(site))

    class _UnhashableMeta(type):
        """Metaclass with __eq__ and no __hash__: classes using it are unhashable."""

        def __eq__(cls, other):
            return cls is other

    class HashlessAdapter(metaclass=_UnhashableMeta):
        pass

    with pytest.raises(TypeError):
        hash(HashlessAdapter)
    HashlessAdapter.__module__ = f"{top}.adapter"
    monkeypatch.setitem(ADAPTER_REGISTRY, "hashlesstest", HashlessAdapter)
    first = adapter_code_id("hashlesstest")
    assert first is not None
    assert adapter_code_id("hashlesstest") == first
    fingerprint = compute_evidence_fingerprint(
        adapter="hashlesstest", table="t1", adapter_options={}, config_values={}
    )
    assert len(fingerprint) == 64
