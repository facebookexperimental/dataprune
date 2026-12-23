# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The moved-clock run, and the tests its library cannot stage.

CI runs the suite under libfaketime, which opens its shared memory
in every process. That takes the lowest free descriptor, so a child
started with a descriptor closed, or with one left free, finds the
shared memory there instead: the premise of a closed-descriptor
test does not hold, however the test then reads. Those tests skip
in that run and run everywhere else.
"""

from __future__ import annotations

import os

import pytest

UNDER_LIBFAKETIME = (
    "FAKETIME" in os.environ and "faketime" in os.environ.get("LD_PRELOAD", "").lower()
)

requires_no_libfaketime = pytest.mark.skipif(
    UNDER_LIBFAKETIME,
    reason="libfaketime opens its shared memory on the lowest free descriptor",
)
