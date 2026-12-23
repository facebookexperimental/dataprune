# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The shared base of DataPrune's own internal errors.

An experimental import (docs/adapter-protocol.md, Experimental).
"""

__all__ = ["DataPruneError"]


class DataPruneError(Exception):
    """Base of DataPrune's own internal errors.

    Internal errors inherit this instead of ``ValueError``, so an
    ``except ValueError`` written for bad input never catches them
    by accident. The stable errors plugin authors see
    (``AdapterError``, ``AdapterOptionsError``, ``NotifyError``)
    keep their own bases.
    """
