# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""__version__ tracks installed distribution metadata."""

import importlib.metadata
import importlib.util

from helpers import TESTS_DIR

import dataprune
import dataprune.cli.app as cli_module

_INIT_PATH = TESTS_DIR.parent / "src" / "dataprune" / "__init__.py"


def _exec_init(monkeypatch, version_fn):
    """Execute __init__.py in a throwaway module with a patched lookup."""
    spec = importlib.util.spec_from_file_location("dataprune_init_check", _INIT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    with monkeypatch.context() as patched:
        patched.setattr(importlib.metadata, "version", version_fn)
        spec.loader.exec_module(module)
    return module


def test_version_tracks_patched_metadata(monkeypatch):
    module = _exec_init(monkeypatch, lambda name: "9.9.9rc1")
    assert module.__version__ == "9.9.9rc1"


def test_version_unknown_when_not_installed(monkeypatch):
    def _missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    module = _exec_init(monkeypatch, _missing)
    assert module.__version__ == "unknown"


def test_cli_has_no_duplicate_version_lookup():
    assert not hasattr(cli_module, "_package_version")
    assert not hasattr(cli_module, "_distribution_version")
    assert cli_module.__version__ is dataprune.__version__
