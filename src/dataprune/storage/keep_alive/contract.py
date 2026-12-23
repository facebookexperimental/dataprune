# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Keep-alive reader shape for the keep-alive guard and decision overlay."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class KeepAliveReader(Protocol):
    """Core's keep-alive read shape: a plain bool and the raw tags (internal).

    What the keep-alive guard and the decision overlay read. A
    plugin adapter's source values reach it only through
    ``KeepAliveView``, which unwraps ``Known`` and raises on ``Unknown``
    and ``Failed``. Not a plugin interface: plugins implement
    ``dataprune.adapters.protocols.KeepAliveProvider``.
    """

    def is_keep_alive(self, table: str, column: str) -> bool:
        """Return whether the column has an explicit keep-alive tag."""
        ...

    def get_keep_alive_tags(self, table: str, column: str) -> list[Any]:
        """Return the raw keep-alive tags for a column."""
        ...
