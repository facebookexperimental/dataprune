# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The store busy timeout, and busy classification by storage contract.

One definition, imported by the store, the CLI, and the guards.
The guard cannot import the store implementation (layering), so the
helpers live here, neutral to all three. Busy classification is by
contract, not by backend: the storage backend translates its lock
failures into ``StoreBusyError`` at its boundary, and that type is
the mark. Core never inspects backend error codes or messages, so a
raw backend error that escapes translation reads as not busy. The
SQLite code classification lives in the backend, next to the
translation.
"""

from __future__ import annotations

import math
import os

from dataprune.storage.contracts import StoreBusyError

# Seconds a store connection waits for any lock before failing.
# Overridden by DATAPRUNE_STORE_BUSY_TIMEOUT (seconds); see
# busy_timeout_seconds(). Both read-write and read-only opens use it.
_BUSY_TIMEOUT_ENV_VAR = "DATAPRUNE_STORE_BUSY_TIMEOUT"
_DEFAULT_BUSY_TIMEOUT_SECONDS = 30.0
_MIN_BUSY_TIMEOUT_SECONDS = 0.1
_MAX_BUSY_TIMEOUT_SECONDS = 3600.0


def busy_timeout_seconds(explicit: float | None = None) -> float:
    """Busy timeout for store connections: env, then the explicit value, then default.

    The environment variable wins over an explicit value (the config
    value), so callers pass the config value through and this resolves
    the precedence in one place. An empty or blank env value means
    "not set". Anything else must parse as a number of seconds inside
    the valid range; anything else is a loud error, never a silent
    fall back to the default. 0.1 s is a policy floor, not a
    truncation point: SQLite takes an integer number of milliseconds,
    so only a wait below ~1 ms would truncate to a zero timeout (no
    waiting at all), and a wait at 2147484 s and above would overflow
    it — both outside the valid range and rejected here.
    """
    raw = os.environ.get(_BUSY_TIMEOUT_ENV_VAR, "").strip()
    if raw:
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(
                f"{_BUSY_TIMEOUT_ENV_VAR} must be between {_MIN_BUSY_TIMEOUT_SECONDS} and"
                f" {_MAX_BUSY_TIMEOUT_SECONDS} seconds, got {raw!r}"
            ) from None
        if not math.isfinite(value) or not (
            _MIN_BUSY_TIMEOUT_SECONDS <= value <= _MAX_BUSY_TIMEOUT_SECONDS
        ):
            raise ValueError(
                f"{_BUSY_TIMEOUT_ENV_VAR} must be between {_MIN_BUSY_TIMEOUT_SECONDS} and"
                f" {_MAX_BUSY_TIMEOUT_SECONDS} seconds, got {raw!r}"
            )
        return value
    if explicit is not None:
        if not math.isfinite(explicit) or not (
            _MIN_BUSY_TIMEOUT_SECONDS <= explicit <= _MAX_BUSY_TIMEOUT_SECONDS
        ):
            raise ValueError(
                "busy_timeout_seconds must be between "
                f"{_MIN_BUSY_TIMEOUT_SECONDS} and {_MAX_BUSY_TIMEOUT_SECONDS} seconds, "
                f"got {explicit!r}"
            )
        return explicit
    return _DEFAULT_BUSY_TIMEOUT_SECONDS


def is_busy_error(exc: BaseException) -> bool:
    """True for a storage busy failure: a lock holder, not corruption.

    Classification is by contract: the backend marks a lock failure
    by raising ``StoreBusyError``, so the type is the whole signal —
    however the error was built. Any other failure, including a raw
    backend error that escaped translation, reads as not busy.
    """
    return isinstance(exc, StoreBusyError)
