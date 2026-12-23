# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Typed errors for the service layer, storage-neutral.

Storage errors wrap the backend's original exception: ``str()`` is the
original message and ``wrapped`` is the original exception, so callers
print the original text while matching on the type. ``__cause__`` is
set the same way, but a later ``raise ... from`` can replace it, so
callers that need the original read ``wrapped``.
"""

from __future__ import annotations

from collections.abc import Sequence

from dataprune.core.keep_alive.holds import RekeyItem
from dataprune.core.recommendations import IllegalTransitionError as IllegalTransitionError
from dataprune.core.recommendations import (
    RecommendationNotFoundError as RecommendationNotFoundError,
)
from dataprune.core.runs import EvidenceUndecodableError as EvidenceUndecodableError
from dataprune.core.runs import RunRecordTooNewError as RunRecordTooNewError
from dataprune.core.runs import StoredRunError as StoredRunError
from dataprune.errors import DataPruneError


class DecisionInputError(DataPruneError):
    """A decision request the caller must fix.

    ``usage`` selects the exit code: True maps to a usage error
    (exit 2), False to a plain failure (exit 1).

    Args:
        message: Error message.
        usage: True for a usage error, False for a plain failure.
    """

    def __init__(self, message: str, *, usage: bool = False) -> None:
        super().__init__(message)
        self.usage = usage


class AmbiguousDecisionAdapterError(DataPruneError):
    """A column with recommendations under several adapters, no pin to break the tie."""


class DecisionRefusedError(Exception):
    """A decision the gates refused.

    Args:
        kind: Refusal kind.
        detail: Refusal detail.
    """

    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(detail or kind)
        self.kind = kind
        self.detail = detail


class DecisionTargetReadError(Exception):
    """A store listing failed while resolving a decision target.

    The listing error is not a storage error: the caller refuses
    with this error's message, naming the table and the listing
    error's type and message, instead of a traceback. Nothing is
    recorded: resolution happens before the decision transaction.

    Args:
        table: Table the listing was for.
        exc: The listing error.
    """

    def __init__(self, table: str, exc: BaseException) -> None:
        super().__init__(
            f"could not read decisions for table {table!r}: {type(exc).__name__}: {exc}"
        )
        self.table = table
        self.wrapped = exc


class IdempotencyConflictError(Exception):
    """A request id was reused with different parameters.

    Args:
        message: Error message.
    """

    def __init__(self, message: str = "request_id already used with different parameters") -> None:
        super().__init__(message)


class EmitRecheckRefusalError(Exception):
    """A recording-time recheck refused the emission.

    Holds, state, or version changed between selection and
    recording. Nothing was recorded and nothing was printed:
    the caller refuses without claiming an emission happened.

    Args:
        reason: Why the recheck refused.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class DecisionRecordedUnconfirmedError(Exception):
    """A decision committed, but reading it back failed.

    The event landed; only the confirmation read failed. Callers must
    report it as recorded, never as "nothing was recorded".
    """

    def __init__(self) -> None:
        super().__init__(
            "decision recorded but reading it back failed (store busy, or the row moved); check with history"
        )


class HoldImportRefusedError(DataPruneError):
    """A hold import refused: every refused entry, nothing recorded.

    Raised before any write, with one line per refused entry, so the
    caller prints every entry the import refused.

    Args:
        message: Refusal message, one line per refused entry.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)


class RekeyRefusedError(Exception):
    """An atomic rekey refused: a group changed or conflicted, so nothing applied.

    Raised inside the write transaction, rolling all of it back.

    Args:
        items: Planned items with applied statuses, for the caller
            to report the changed or conflicting groups.
    """

    def __init__(self, items: Sequence[RekeyItem] = ()) -> None:
        super().__init__("rekey refused: a planned move changed or conflicts; nothing was changed")
        self.items = list(items)
