# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Databricks profile and log-scrubbing failures stay clean.

A non-UTF-8 ``.databrickscfg`` names the file without echoing
its bytes, and log scrubbing redacts a surrogate-bearing secret
instead of breaking the error path it protects.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from dataprune.adapters.databricks import DatabricksAdapter, DatabricksAdapterError
from dataprune.adapters.databricks.connection import _ScrubbingHandler, scrub_text


def test_non_utf8_profile_file_names_the_file(tmp_path: Path, monkeypatch) -> None:
    cfg = tmp_path / ".databrickscfg"
    cfg.write_bytes(b"[prod]\nhost = \xff\ntoken = secret-token-value\n")
    monkeypatch.setenv("DATABRICKS_CONFIG_FILE", str(cfg))
    with pytest.raises(DatabricksAdapterError) as caught:
        DatabricksAdapter.read_connection_profile("prod")
    assert "not valid UTF-8" in str(caught.value)
    assert str(cfg) in str(caught.value)
    assert "secret-token-value" not in str(caught.value)


def test_scrub_text_redacts_surrogate_secret() -> None:
    secret = "\udcffabc"
    text = "token \udcffabc and %FFabc and \udcffabc again"
    redacted = scrub_text(text, secrets=(secret,))
    assert "\udcff" not in redacted
    assert "%FFabc" not in redacted
    assert redacted.count("<redacted>") == 3


def test_scrubbing_handler_redacts_surrogate_secret(monkeypatch) -> None:
    monkeypatch.setenv("DATABRICKS_TOKEN", "\udcffabc")
    handler = _ScrubbingHandler()
    record = logging.LogRecord(
        name="test",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="token \udcffabc leaked",
        args=(),
        exc_info=None,
    )
    handler.emit(record)
    assert record.msg == "token <redacted> leaked"
    assert record.args == ()
