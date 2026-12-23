# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The notifier example in docs/adapter-protocol.md runs as documented.

The example is the ``file_pair`` code block: a notifier whose path
comes from its own settings. Extracting it by its marker (rather
than by line number) keeps the test on the example even as the
surrounding doc moves; if the example moves to ``examples/``, this
test moves with it.
"""

from __future__ import annotations

import re
from pathlib import Path

from helpers import TESTS_DIR

from dataprune.notifiers.protocol import PipelineResult

REPO_ROOT = TESTS_DIR.parent


def _notifier_example_code() -> str:
    doc = (REPO_ROOT / "docs" / "adapter-protocol.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", doc, re.DOTALL)
    matches = [block for block in blocks if "file_pair" in block]
    assert len(matches) == 1, len(matches)
    return matches[0]


def test_notifier_example_runs_and_writes_the_documented_line(tmp_path: Path) -> None:
    namespace: dict[str, object] = {}
    exec(_notifier_example_code(), namespace)
    options_cls = namespace["FileNotifierOptions"]
    factory = namespace["file_factory"]
    assert namespace["file_pair"] == (factory, options_cls)
    notes = tmp_path / "notes.txt"
    notifier = factory(options_cls(path=str(notes)), "file")
    result = PipelineResult(table="orders", total_columns=2, prunable=["a", "b"])
    assert notifier.notify(result) == ""
    assert notes.read_text(encoding="utf-8") == "scan of orders: 2 prunable\n"
