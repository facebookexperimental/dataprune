# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Config description coverage — warns (does not fail) on gaps.

docs/configuration.md is generated from Field descriptions
(scripts/generate_config_reference.py); keys without one render as "no
description provided". These tests keep gaps visible in CI without blocking
merges: a missing description is a docs TODO, not a build break.
"""

from __future__ import annotations

import typing
import warnings

import pytest
from pydantic import BaseModel

from dataprune.core.config import GUARD_SECTION_NAMES, DataPruneConfig


def _nested_model(field: object) -> type[BaseModel] | None:
    ann = field.annotation  # type: ignore[attr-defined]
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        return ann
    for arg in typing.get_args(ann) or ():
        if isinstance(arg, type) and issubclass(arg, BaseModel):
            return arg
    return None


def _walk(model: type[BaseModel], prefix: str, missing: list[str], seen: set) -> None:
    if model in seen:
        return
    seen.add(model)
    for name, field in model.model_fields.items():
        dotted = f"{prefix}.{name}" if prefix else name
        if not (field.description or "").strip():
            missing.append(dotted)
        nested = _nested_model(field)
        if nested is not None:
            _walk(nested, dotted, missing, seen)


def find_missing_descriptions() -> list[str]:
    """Dotted keys reachable from DataPruneConfig that lack a description."""
    missing: list[str] = []
    _walk(DataPruneConfig, "", missing, set())
    return missing


def find_blank_summaries() -> list[str]:
    """Guard section keys whose field summary is missing or blank."""
    return [
        key
        for key in GUARD_SECTION_NAMES
        if not (DataPruneConfig.model_fields[key].description or "").strip()
    ]


def check_descriptions() -> None:
    """Warn (never fail) about config keys without a description."""
    missing = find_missing_descriptions()
    if missing:
        warnings.warn(
            "Config keys without Field(description=...) render as 'no description "
            "provided' in docs/configuration.md:\n" + "\n".join(f"  - {key}" for key in missing),
            UserWarning,
            stacklevel=2,
        )


def check_summaries() -> None:
    """Warn (never fail) about blank section summaries."""
    missing = find_blank_summaries()
    if missing:
        warnings.warn(
            "Guard sections with a blank Field description:\n"
            + "\n".join(f"  - {key}" for key in missing),
            UserWarning,
            stacklevel=2,
        )


def test_config_descriptions_warn_on_missing():
    check_descriptions()


def test_section_summaries_warn_on_blank():
    check_summaries()


def test_missing_description_warning_fires(monkeypatch):
    """The warning must actually trigger when a gap exists."""
    monkeypatch.setattr(DataPruneConfig.model_fields["adapter"], "description", None)
    with pytest.warns(UserWarning, match="adapter"):
        check_descriptions()


def test_blank_summary_warning_fires(monkeypatch):
    """The warning must actually trigger when a summary is blank."""
    monkeypatch.setattr(DataPruneConfig.model_fields["usage_guard"], "description", "")
    with pytest.warns(UserWarning, match="usage_guard"):
        check_summaries()


def test_generator_renders_placeholder_for_missing_description(monkeypatch):
    """Undescribed keys render visibly instead of failing generation."""
    import scripts.generate_config_reference as gen

    monkeypatch.setattr(DataPruneConfig.model_fields["adapter"], "description", "")
    text = gen.generate()
    adapter_row = next(line for line in text.splitlines() if line.startswith("| `adapter` |"))
    assert adapter_row.endswith(f"| {gen.NO_DESCRIPTION} |")
