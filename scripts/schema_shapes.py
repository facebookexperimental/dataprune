# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""List and inspect the deterministic synthetic-table presets.

The presets themselves live in ``dataprune.adapters.schema_shapes``;
this script is a development aid for listing them and checking one
shape's fingerprint, not part of the shipped package.

Usage:
    python scripts/schema_shapes.py [--list] [--shape NAME] [--seed N]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from dataprune.adapters.schema_shapes import (  # noqa: E402
    SCHEMA_PRESETS,
    create_adapter_for_shape,
    get_preset,
)


def main(argv: list[str] | None = None) -> int:
    """List presets, or show one shape's details and fingerprint.

    Returns:
        Process exit code: 0 normally, 1 for an unknown shape.
    """
    parser = argparse.ArgumentParser(description="DataPrune schema shape presets — list & inspect.")
    parser.add_argument("--list", action="store_true", help="List all presets")
    parser.add_argument("--shape", type=str, help="Show details for a shape")
    parser.add_argument("--seed", type=int, default=42, help="Seed for fingerprint demo")
    args = parser.parse_args(argv)

    if args.list or not args.shape:
        print("Available schema shapes:")
        for name in sorted(SCHEMA_PRESETS.keys()):
            cfg = SCHEMA_PRESETS[name]
            print(
                f"  {name:20s}  cols={cfg.num_columns:4d}  downstream={cfg.downstream_rate:.2f}  keep_alive={cfg.keep_alive_rate:.2f}  — {cfg.description}",
            )
        if not args.shape:
            return 0

    if args.shape:
        try:
            cfg = get_preset(args.shape)
            print(f"Shape: {cfg.name}")
            print(f"  num_columns: {cfg.num_columns}")
            print(f"  usage_distribution: {cfg.usage_distribution}")
            print(f"  age_distribution: {cfg.age_distribution}")
            print(f"  downstream_rate: {cfg.downstream_rate}")
            print(f"  keep_alive_rate: {cfg.keep_alive_rate}")
            print(f"  include_pii: {cfg.include_pii}")
            print(f"  include_protected: {cfg.include_protected}")
            print(f"  description: {cfg.description}")
            adapter = create_adapter_for_shape(cfg, seed=args.seed)
            print(f"  fingerprint(seed={args.seed}): {adapter.get_determinism_fingerprint()}")
            print(f"  columns sample: {[c.name for c in adapter.get_all_columns('t')][:5]} ...")
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
