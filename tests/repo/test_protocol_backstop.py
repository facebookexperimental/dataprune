# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The per-test protocol-cache backstop reports a test that pollutes a cache.

The check runs as the root conftest's fixture, so the self-test loads
that conftest as a plugin in a fresh subprocess and runs one test
that checks a fresh class against a product protocol with the
standard library check. The backstop reports the pollution at the
test's teardown; the subprocess isolates the caches, so the run here
stays clean.
"""

from __future__ import annotations

import os

import pytest
from helpers import TESTS_DIR

pytest_plugins = "pytester"

REPO_ROOT = TESTS_DIR.parent


def test_backstop_reports_polluting_test(pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    """A raw protocol check in a test is reported, not passed silently."""
    pytester.makeconftest('pytest_plugins = "tests.conftest"\n')
    pytester.makepyfile(
        test_polluting="""
        from dataprune.adapters.protocols import UsageProvider


        # Module level, so the class stays alive in the module globals
        # until the teardown snapshot reads the caches: a class defined
        # inside the test can be collected first, and the pollution
        # vanishes from the snapshot.
        class _Probe:
            pass


        def test_pollutes_cache():
            assert isinstance(_Probe(), UsageProvider) is False
        """
    )
    paths = os.pathsep.join(
        part
        for part in (
            str(REPO_ROOT / "src"),
            str(REPO_ROOT),
            str(TESTS_DIR),
            os.environ.get("PYTHONPATH", ""),
        )
        if part
    )
    monkeypatch.setenv("PYTHONPATH", paths)
    result = pytester.runpytest_subprocess("-q", "-p", "no:cacheprovider", "-n", "0")
    assert result.ret != 0
    outcomes = result.parseoutcomes()
    assert outcomes.get("passed", 0) == 1
    assert outcomes.get("errors", 0) >= 1
    assert "changed protocol ABC caches" in result.stdout.str()
    assert "_Probe" in result.stdout.str()
