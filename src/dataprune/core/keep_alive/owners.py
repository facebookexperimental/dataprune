# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Hold ownership: who a hold is held for.

One seam, two functions. The import stores what ``owner_for_record``
gives; the list, the export and the replay check read what
``owner_of`` gives.

A carried hold keeps the owner it carries; any other hold stores
its owner only when it differs from the actor, since the writer
normalizes an equal owner to NULL. The effective owner is the
stored owner, or else the original actor of a carried hold, or
else the actor.
"""

from __future__ import annotations

from dataprune.core.recommendations import DecisionEvent, original_hold_parts


def owner_for_record(entry_owner: str | None, operator: str) -> str | None:
    """Owner an import records for one entry.

    Args:
        entry_owner: Owner the holds JSON entry names, or None.
        operator: Actor running the import.

    Returns:
        The entry's owner when it is set and differs from the
        operator, else None (the operator is the owner).
    """
    if entry_owner is None:
        return None
    return entry_owner if entry_owner != operator else None


def owner_of(event: DecisionEvent) -> str:
    """Owner the list, the export and the replay check show for one event.

    Args:
        event: Stored decision event.

    Returns:
        The stored owner; else the original actor of a carried
        hold (which covers carries stored before owners
        existed); else the actor.
    """
    return event.owner or original_hold_parts(event)[0]
