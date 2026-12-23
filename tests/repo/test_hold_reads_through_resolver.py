# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Raw hold reads stay in resolver sources."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALLOW = {
    "core/hold_resolver.py",
    "core/decision_policy.py",
    "core/keep_alive/holds.py",
    "services/recommendation_expiry.py",
    "services/recommendation_proposals.py",
    "services/recommendation_types.py",
    "services/recommendations.py",
    "core/keep_alive/providers.py",
}
CALLS = {
    "live_keep_alive_hold",
}


def _problems(source: str) -> list[str]:
    tree = ast.parse(source)
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in CALLS:
                    aliases[alias.asname or alias.name] = alias.name
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            name = aliases.get(node.id, node.id)
            if name in CALLS:
                problems.append(f"{node.lineno}:{name}")
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            if node.attr in CALLS | {"get_keep_alive_tags", "is_keep_alive"}:
                problems.append(f"{node.lineno}:{node.attr}")
    return problems


def test_ratchet():
    """No raw hold references outside allow-list."""
    src = ROOT / "src" / "dataprune"
    assert all((src / name).exists() for name in ALLOW)
    problems = []
    for path in src.rglob("*.py"):
        rel = path.relative_to(src).as_posix()
        if rel not in ALLOW:
            problems += [f"{rel}:{item}" for item in _problems(path.read_text())]
    assert problems == []
    for name in ALLOW:
        tree = ast.parse((src / name).read_text())
        calls = {
            n.func.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        assert calls & CALLS, name


def test_ratchet_evasions():
    """Attribute, alias, load and raw repo reads flag."""
    assert _problems("x.live_keep_alive_hold(r)")
    assert _problems("from x import live_keep_alive_hold as f\nf(r)")
    assert _problems("map(live_keep_alive_hold, rows)")
    assert _problems("repo.get_keep_alive_tags(t, c)")
    assert _problems("repo.is_keep_alive(t, c)")
