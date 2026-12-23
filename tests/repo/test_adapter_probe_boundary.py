# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Boundary check: adapter attributes are read directly, with own failures.

Static AST check: code outside `dataprune/adapters/` reads adapter
attributes directly with `getattr` / `hasattr`, and each call site
records its own failures (a data-source failure, unknown, or a
refusal for a malformed answer). No accessor for a hook that feeds
a verdict, a guard, or an emit decision coerces errors or
truthiness: the twelve `adapter_*` accessors that did so are
deleted, and nothing in `src`, `docs`, or `tests` may reference
them. The remaining `adapter_*` accessors in
`dataprune.adapters._accessors` serve other hooks, and their set is
frozen in `EXPECTED_ACCESSORS`: a new accessor fails here until it
is checked against the rule in `docs/adapter-protocol.md`. The
direct-read sites are inventoried in `DIRECT_SITES`, each with how
it handles failures; a new site fails until it is checked the
same way. The read names live in `docs/adapter-protocol.md`; keep
`PROBED_NAMES` in sync with that table.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import layering_table as _table
import pytest
from helpers import TESTS_DIR

# Adapter attributes probed by name, directly at the call site.
# `list_for_table` / `list_all` are not here: they probe the keep-alive
# repo, not the adapter.
PROBED_NAMES: frozenset[str] = frozenset(
    {
        "adapter_api_version",
        "canonical_table",
        "canonical_table_offline",
        "cleanup_list_path",
        "cleanup_snippet_data",
        "close",
        "config_path",
        "database",
        "declared_capabilities",
        "describe_connection",
        "display_name",
        "driver_available",
        "driver_extra",
        "emit_dialect",
        "emit_header_notes",
        "emit_refusal",
        "get_artifact_warnings",
        "get_keep_alive_tags",
        "get_non_blocking_consumers",
        "get_relation_name",
        "keep_alive_tag_matcher",
        "lineage_guard_default",
        "offline_context_evident",
        "option_specs",
        "read_connection_profile",
        "run_record_data",
        "scan_source_lines",
        "scan_warning_key",
        "schema",
        "set_scan_context",
        "synthetic_data",
        "usage_is_static_lineage_only",
        "usage_latency_note",
        "usage_review_reason",
    }
)

# Deleted fail-open accessors: nothing may reference them.
# A reference here would trip the check below, including in this file:
# the names below appear only as string constants, never as code.
DELETED_ACCESSORS: frozenset[str] = frozenset(
    {
        "adapter_relation_name",
        "adapter_last_usage_ds",
        "adapter_usage_review_reason",
        "adapter_usage_is_static_lineage_only",
        "adapter_non_blocking_consumers",
        "adapter_keep_alive_tags",
        "adapter_cleanup_has_entries",
        "adapter_cleanup_coverage_warning",
        "adapter_cleanup_list_path",
        "adapter_cleanup_snippet_flat_for",
        "adapter_cleanup_flat_covers_table",
        "adapter_database",
        "adapter_declared_capabilities",
        "adapter_scan_tag_matcher",
        "adapter_schema",
        "adapter_tag_table_for_match",
    }
)


# The `adapter_*` accessors that may exist, frozen. A new accessor fails
# the check below until it is checked against the rule in
# `docs/adapter-protocol.md` and added here with its callers.
EXPECTED_ACCESSORS: frozenset[str] = frozenset(
    {
        "adapter_artifact_warnings",
        "adapter_canonical_table",
        "adapter_canonical_table_offline",
        "adapter_cleanup_snippet_data",
        "adapter_close",
        "adapter_defines_hook",
        "adapter_describe_connection",
        "adapter_ddl_target",
        "adapter_display_name",
        "adapter_driver_available",
        "adapter_driver_extra",
        "adapter_emit_dialect",
        "adapter_emit_header_notes",
        "adapter_emit_refusal",
        "adapter_has_canonical_table",
        "adapter_has_close",
        "adapter_keep_alive_tag_matcher",
        "adapter_lineage_guard_default",
        "adapter_offline_context_evident",
        "adapter_option_specs",
        "adapter_quoted_identifier_refusal",
        "adapter_read_connection_profile",
        "adapter_run_record_data",
        "adapter_scan_source_lines",
        "adapter_scan_stale_table_replacement",
        "adapter_scan_warning_key",
        "adapter_set_scan_context",
        "adapter_offline_source_note",
        "adapter_source_generated_at",
        "adapter_relation_absent",
        "adapter_stale_match_name",
        "adapter_stale_table_replacement",
        "adapter_synthetic_data",
        "adapter_table_aliases",
        "adapter_table_aliases_offline",
        "adapter_usage_latency_note",
    }
)

# Every direct read of an adapter hook outside `dataprune/adapters/`,
# with how the site handles a failure or a malformed answer. The
# check below fails on a site not listed here and on a listed site
# that is gone, so the inventory cannot go stale. `declared_capabilities`
# is not here: it reads via `vars()`, never `getattr` (see
# `test_declared_capabilities_reads_via_vars`).
DIRECT_SITES: dict[tuple[str, str], str] = {
    (
        "src/dataprune/core/adapter_values.py",
        "get_relation_name",
    ): "A raise records a data-source failure in the pipeline and reads as unknown in the spelling probe; a non-string or blank answer reads as no relation.",
    (
        "src/dataprune/core/pipeline.py",
        "usage_is_static_lineage_only",
    ): "A raise or a non-bool answer records a data-source failure; classic handling applies.",
    (
        "src/dataprune/core/pipeline.py",
        "usage_review_reason",
    ): "A raise, a non-callable hook, a non-string non-None answer, or a blank answer records a failure; survivors stay kept.",
    (
        "src/dataprune/core/pipeline.py",
        "cleanup_list_path",
    ): "A non-string or blank answer reads as no path recorded.",
    (
        "src/dataprune/core/guards/cleanup_list.py",
        "cleanup_list_path",
    ): "First non-blank string among cleanup_list_path and config_path; otherwise the generic label.",
    (
        "src/dataprune/core/guards/cleanup_list.py",
        "config_path",
    ): "Fallback name for the scheduled-verdict source label only.",
    (
        "src/dataprune/core/guards/keep_alive.py",
        "get_keep_alive_tags",
    ): "A raise fails closed (keep); a non-list answer is a recorded provider error, still keep.",
    (
        "src/dataprune/core/guards/lineage.py",
        "get_non_blocking_consumers",
    ): "A raise or a non-list answer is recorded on the verdict; entries are listed as informational only.",
}


def _referenced_names(source: str) -> set[str]:
    """Deleted-accessor names referenced as code in one source file.

    String constants do not count: the list above names them as
    strings, and a docstring may quote one.
    """
    names = set()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in DELETED_ACCESSORS:
            names.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in DELETED_ACCESSORS:
            names.add(node.attr)
        elif isinstance(node, ast.alias) and node.name.split(".")[-1] in DELETED_ACCESSORS:
            names.add(node.name.split(".")[-1])
    return names


@dataclass(frozen=True)
class ProbeUse:
    """One `getattr` / `hasattr` probe of an adapter attribute."""

    file: str
    name: str
    lineno: int
    func: str


class _ProbeVisitor(ast.NodeVisitor):
    """Collects probe uses, tracking `for` bindings to probe literals."""

    def __init__(self, filename: str) -> None:
        self.filename = filename
        self.uses: list[ProbeUse] = []
        self.scopes: list[dict[str, set[str]]] = [{}]

    def _bindings(self, name: str) -> set[str]:
        found: set[str] = set()
        for scope in reversed(self.scopes):
            found |= scope.get(name, set())
        return found

    def _bind(self, name: str, names: set[str]) -> None:
        self.scopes[-1].setdefault(name, set()).update(names)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.scopes.append({})
        self.generic_visit(node)
        self.scopes.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.scopes.append({})
        self.generic_visit(node)
        self.scopes.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.scopes.append({})
        self.generic_visit(node)
        self.scopes.pop()

    def visit_For(self, node: ast.For) -> None:
        if isinstance(node.target, ast.Name) and isinstance(node.iter, (ast.Tuple, ast.List)):
            bound = {
                elt.value
                for elt in node.iter.elts
                if isinstance(elt, ast.Constant)
                and isinstance(elt.value, str)
                and elt.value in PROBED_NAMES
            }
            if bound:
                self._bind(node.target.id, bound)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if (
            isinstance(node.func, ast.Name)
            and node.func.id in ("getattr", "hasattr")
            and len(node.args) >= 2
        ):
            name_arg = node.args[1]
            if isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str):
                names = {name_arg.value} if name_arg.value in PROBED_NAMES else set()
            elif isinstance(name_arg, ast.Name):
                names = self._bindings(name_arg.id)
            else:
                names = set()
            for name in sorted(names):
                self.uses.append(
                    ProbeUse(
                        file=self.filename,
                        name=name,
                        lineno=node.lineno,
                        func=node.func.id,
                    )
                )
        self.generic_visit(node)


def _find_adapter_probes(source: str, filename: str) -> list[ProbeUse]:
    """Probe uses in one source file."""
    visitor = _ProbeVisitor(filename)
    visitor.visit(ast.parse(source, filename=filename))
    return visitor.uses


def test_no_deleted_accessor_references():
    """Nothing in src, docs, or tests references a deleted accessor."""
    root = TESTS_DIR.parent
    found: list[str] = []
    for path in sorted((root / "src").rglob("*.py")):
        for name in sorted(_referenced_names(path.read_text(encoding="utf-8"))):
            found.append(f"{path.relative_to(root)}: {name}")
    for path in sorted((root / "tests").rglob("*.py")):
        for name in sorted(_referenced_names(path.read_text(encoding="utf-8"))):
            found.append(f"{path.relative_to(root)}: {name}")
    for path in sorted((root / "docs").rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        for name in sorted(DELETED_ACCESSORS):
            if name in text:
                found.append(f"{path.relative_to(root)}: {name}")
    assert not found, (
        "Deleted fail-open accessor still referenced; probe directly instead:\n" + "\n".join(found)
    )


def _defined_accessors() -> set[str]:
    """`adapter_*` functions defined by any adapter boundary module.

    The boundary is split across the modules named by
    ``ADAPTER_BOUNDARY_MODULES``; the frozen set is the union of
    their top-level definitions, so an accessor added to any of
    them fails until it is checked.
    """
    found: set[str] = set()
    for module in _table.ADAPTER_BOUNDARY_MODULES:
        parts = module.split(".")
        assert parts[0] == _table.PACKAGE_NAME, module
        path = _table.DATAPRUNE_ROOT / Path(*parts[1:]).with_suffix(".py")
        assert path.is_file(), f"boundary module missing: {module}"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found.update(
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("adapter_")
        )
    return found


def test_adapter_accessor_set_is_frozen():
    """The `adapter_*` accessor set is exactly `EXPECTED_ACCESSORS`."""
    found = _defined_accessors()
    assert found == set(EXPECTED_ACCESSORS), (
        "Accessor set changed; check the new accessor against the rule in "
        "docs/adapter-protocol.md, then update EXPECTED_ACCESSORS:\n"
        f"added: {sorted(found - set(EXPECTED_ACCESSORS))}\n"
        f"removed: {sorted(set(EXPECTED_ACCESSORS) - found)}"
    )


def _all_direct_reads() -> list[ProbeUse]:
    """Direct adapter-hook reads in `src` outside `dataprune/adapters/`."""
    root = TESTS_DIR.parent
    src = root / "src" / "dataprune"
    found: list[ProbeUse] = []
    for path in sorted(src.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel.startswith("src/dataprune/adapters/"):
            continue
        found.extend(_find_adapter_probes(path.read_text(encoding="utf-8"), rel))
    return found


def test_direct_hook_reads_match_inventory():
    """Direct reads in `src` are exactly the inventoried `DIRECT_SITES`."""
    found = {(u.file, u.name) for u in _all_direct_reads()}
    assert found == set(DIRECT_SITES), (
        "Direct hook reads changed; check each new site against the rule in "
        "docs/adapter-protocol.md, then update DIRECT_SITES:\n"
        f"unlisted sites: {sorted(found - set(DIRECT_SITES))}\n"
        f"stale inventory entries: {sorted(set(DIRECT_SITES) - found)}"
    )


def test_declared_capabilities_reads_via_vars():
    """`declared_capabilities` reads via `vars()`, never `getattr`."""
    source = (TESTS_DIR.parent / "src" / "dataprune" / "core" / "pipeline.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_declared_attr":
            assert any(
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id == "vars"
                and child.args
                and isinstance(child.args[0], ast.Name)
                and child.args[0].id == "provider"
                for child in ast.walk(node)
            ), "_declared_attr must read the provider's own dict via vars(provider)"
            return
    raise AssertionError("no _declared_attr in pipeline.py")


def test_probe_checker_flags_each_pattern():
    cases = {
        "getattr literal": 'getattr(adapter, "close", None)\n',
        "hasattr literal": 'hasattr(adapter, "database")\n',
        "getattr no default": 'getattr(adapter, "schema")\n',
        "hook name": 'getattr(cls, "emit_dialect", None)\n',
        "loop variable": (
            'for attr in ("cleanup_list_path", "config_path"):\n    getattr(provider, attr, None)\n'
        ),
        "loop variable mixed": (
            'for attr in ("cleanup_list_path", "other"):\n    getattr(provider, attr, None)\n'
        ),
    }
    for name, source in cases.items():
        uses = _find_adapter_probes(source, "synthetic.py")
        assert uses, f"{name} not flagged"
    assert {u.name for u in _find_adapter_probes(cases["loop variable"], "synthetic.py")} == {
        "cleanup_list_path",
        "config_path",
    }
    innocent = (
        'getattr(result, "warnings", None)\n'
        'hasattr(result, "metadata")\n'
        'getattr(cfg, "keep_alive", None)\n'
        'getattr(provider, "list_for_table", None)\n'
        "x = getattr(obj, name, None)\n"
        'for attr in ("other", "names"):\n'
        "    getattr(provider, attr, None)\n"
        "adapter.close()\n"
        "adapter.describe()\n"
    )
    assert _find_adapter_probes(innocent, "synthetic.py") == []


def test_probe_checker_reports_direct_probes():
    source = (
        'fn = getattr(provider, "usage_review_reason", None)\n'
        'warning = getattr(provider, "get_relation_name", None)\n'
        'for attr in ("cleanup_list_path", "config_path"):\n'
        "    path = getattr(provider, attr, None)\n"
    )
    uses = _find_adapter_probes(source, "src/dataprune/core/guards/cleanup_list.py")
    assert {u.name for u in uses} == {
        "usage_review_reason",
        "get_relation_name",
        "cleanup_list_path",
        "config_path",
    }
    assert len(uses) == 4


RETYPED_HOOKS: frozenset[str] = frozenset(
    {
        "get_all_columns",
        "get_column_usage",
        "get_recency_checkpoint_columns",
        "get_relation_name",
        "get_downstream_consumers",
        "get_non_blocking_consumers",
        "resolve_owner",
        "resolve_owner_contact",
        "is_on_cleanup_list",
        "get_cleanup_list_version",
        "covers_table",
        "usage_as_of",
    }
)

BOUNDARY_MODULES: frozenset[str] = frozenset(
    {
        "__init__.py",
        "_accessors.py",
        "_contract.py",
        "_registry.py",
        "_seconds_options.py",
        "_values.py",
        "protocols.py",
        "options.py",
        "discovery.py",
        "prefetch.py",
    }
)
# _three_part.py, _identifiers.py and _session.py are shared
# warehouse-adapter implementation plumbing.
IMPLEMENTATION_MODULES: frozenset[str] = frozenset(
    {
        "duckdb_adapter.py",
        "dbt_adapter.py",
        "schema_shapes.py",
        "_three_part.py",
        "_identifiers.py",
        "_session.py",
        "databricks",
        "snowflake",
    }
)

_VIEW = "pipeline-wrapped guard view"
_FIELD = "data field, not an adapter"
_KEY = "stored or metadata key"
_RETYPED_NAME_SITES: dict[tuple[str, str, str, str], str] = {
    (
        "src/dataprune/adapters/_contract.py",
        "literal",
        "covers_table",
        "check_coverage_pair",
    ): "pair presence only, never calls",
    (
        "src/dataprune/core/guards/lineage.py",
        "attribute",
        "get_downstream_consumers",
        "provider",
    ): _VIEW,
    (
        "src/dataprune/core/guards/lineage.py",
        "literal",
        "get_non_blocking_consumers",
        "_classify_column",
    ): _VIEW,
    (
        "src/dataprune/core/guards/cleanup_list.py",
        "attribute",
        "is_on_cleanup_list",
        "provider",
    ): _VIEW,
    (
        "src/dataprune/core/guards/cleanup_list.py",
        "attribute",
        "get_cleanup_list_version",
        "provider",
    ): _VIEW,
    (
        "src/dataprune/core/guards/cleanup_list.py",
        "literal",
        "covers_table",
        "_provider_covers_table",
    ): _VIEW,
    ("src/dataprune/core/evidence.py", "attribute", "usage_as_of", "rec"): _FIELD,
    ("src/dataprune/core/evidence.py", "attribute", "usage_as_of", "card"): _FIELD,
    ("src/dataprune/core/guards/usage.py", "attribute", "usage_as_of", "context"): _FIELD,
    ("src/dataprune/core/guards/usage.py", "attribute", "usage_as_of", "inputs"): _FIELD,
    ("src/dataprune/core/guards/usage.py", "literal", "usage_as_of", "_build_metadata"): _KEY,
    ("src/dataprune/core/models.py", "attribute", "usage_as_of", "self"): _FIELD,
    ("src/dataprune/core/models.py", "literal", "usage_as_of", "to_dict"): _KEY,
    ("src/dataprune/core/pipeline.py", "attribute", "usage_as_of", "work"): _FIELD,
    ("src/dataprune/core/pipeline.py", "attribute", "usage_as_of", "discovery"): _FIELD,
    ("src/dataprune/core/runs.py", "attribute", "usage_as_of", "card"): _FIELD,
    ("src/dataprune/core/runs.py", "attribute", "usage_as_of", "self"): _FIELD,
    ("src/dataprune/core/runs.py", "literal", "usage_as_of", "<module>"): _KEY,
    ("src/dataprune/core/runs.py", "literal", "usage_as_of", "to_dict"): _KEY,
    ("src/dataprune/core/runs.py", "literal", "usage_as_of", "from_dict"): _KEY,
    (
        "src/dataprune/core/runs.py",
        "literal",
        "usage_as_of",
        "from_result",
    ): "PipelineResult field read",
    ("src/dataprune/storage/sqlite_backend.py", "attribute", "usage_as_of", "card"): _FIELD,
    ("src/dataprune/storage/sqlite_backend.py", "attribute", "usage_as_of", "run.record"): _FIELD,
}

_DYNAMIC_NAME_SITES: dict[tuple[str, str, str], str] = {
    ("src/dataprune/_output_guard.py", "inner", "sys"): "stdout/stderr stream",
    ("src/dataprune/_output_guard.py", "__getattr__", "inner"): "wrapped text stream",
    ("src/dataprune/_output_guard.py", "install_output_guard", "sys"): "stdout/stderr stream",
    ("src/dataprune/_output_guard.py", "_pin_current", "sys"): "stdout/stderr stream",
    ("src/dataprune/adapters/__init__.py", "__getattr__", "module"): "lazy module export table",
    (
        "src/dataprune/adapters/__init__.py",
        "_ensure_builtins_registered",
        "module",
    ): "built-in class table",
    (
        "src/dataprune/adapters/_accessors.py",
        "_resolve_hook",
        "adapter",
    ): "generic dispatcher; caller names caught by attribute/literal/dynamic rules",
    (
        "src/dataprune/adapters/_accessors.py",
        "_attr_hook",
        "cls",
    ): "generic class-attribute dispatcher; caller literals checked",
    (
        "src/dataprune/adapters/_accessors.py",
        "_probed_callable",
        "instance",
    ): "private probe helper; callers pass checked literals",
    (
        "src/dataprune/adapters/_accessors.py",
        "adapter_defines_hook",
        "cls",
    ): "presence only, never calls",
    ("src/dataprune/adapters/_contract.py", "_raw_attribute", "cls"): "signature inspection only",
    (
        "src/dataprune/adapters/_contract.py",
        "check_method_signature",
        "cls",
    ): "signature inspection only",
    (
        "src/dataprune/adapters/_contract.py",
        "provides_protocol",
        "protocol",
    ): "protocol member callability",
    (
        "src/dataprune/adapters/discovery.py",
        "check_adapter_contract",
        "cls",
    ): "required-method presence only",
    ("src/dataprune/adapters/options.py", "validate_option_specs", "spec"): "option-spec fields",
    ("src/dataprune/cli/commands/config_show.py", "_model_values", "model"): "config fields",
    (
        "src/dataprune/cli/commands/config_show.py",
        "_showable_values",
        "options",
    ): "config fields",
    (
        "src/dataprune/cli/commands/config_show.py",
        "_value_holds_secret",
        "value",
    ): "config fields",
    (
        "src/dataprune/cli/commands/config_show.py",
        "_notifier_setting_values",
        "options",
    ): "config fields",
    (
        "src/dataprune/cli/commands/config_show.py",
        "resolve_config_show",
        "cfg",
    ): "guard config fields",
    (
        "src/dataprune/cli/commands/config_show.py",
        "_route_values",
        "route",
    ): "route config fields",
    ("src/dataprune/cli/output.py", "__getattr__", "_guard_inner()"): "wrapped console",
    (
        "src/dataprune/core/guards/cleanup_list.py",
        "_provider_list_path",
        "provider",
    ): "literal tuple cleanup_list_path/config_path",
    ("src/dataprune/core/models.py", "_lookup", "raw"): "tag fields",
    ("src/dataprune/notifiers/builtins.py", "columns_by_team", "result"): "result column groups",
    ("src/dataprune/notifiers/builtins.py", "columns_by_team", "group"): "notification groups",
}


@dataclass(frozen=True)
class BoundaryFinding:
    file: str
    rule: str
    name: str
    expr: str
    line: int
    function: str


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    return node.func.attr if isinstance(node.func, ast.Attribute) else ""


def _boundary_findings(source: str, filename: str) -> list[BoundaryFinding]:
    tree = ast.parse(source, filename=filename)
    parents: dict[ast.AST, ast.AST] = {}
    functions: dict[ast.AST, str] = {}

    def walk(node: ast.AST, function: str = "<module>") -> None:
        for child in ast.iter_child_nodes(node):
            parents[child] = node
            current = (
                child.name
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                else function
            )
            functions[child] = current
            walk(child, current)

    walk(tree)

    def literal_exempt(node: ast.Constant) -> bool:
        ancestor: ast.AST = node
        while ancestor in parents:
            ancestor = parents[ancestor]
            if filename.endswith("adapters/_contract.py") and isinstance(
                ancestor, (ast.Assign, ast.AnnAssign)
            ):
                targets = (
                    ancestor.targets if isinstance(ancestor, ast.Assign) else [ancestor.target]
                )
                if {t.id for t in targets if isinstance(t, ast.Name)} & {
                    "HOOK_SPECS",
                    "EXPERIMENTAL_HOOKS",
                    "REQUIRED_METHODS",
                    "__all__",
                }:
                    return True
        parent = parents.get(node)
        if isinstance(parent, ast.keyword) and parent.arg == "want":
            call = parents.get(parent)
            return isinstance(call, ast.Call) and _call_name(call) in {
                "call_provider",
                "coerce_string_list",
            }
        if isinstance(parent, ast.keyword) and parent.arg == "method":
            call = parents.get(parent)
            return isinstance(call, ast.Call) and _call_name(call) in {
                "typed_value_error",
                "source_text_error",
                "_validate_list_result",
            }
        if isinstance(parent, ast.Call) and len(parent.args) > 1 and parent.args[1] is node:
            return _call_name(parent) in {
                "adapter_defines_hook",
                "typed_value_error",
                "source_text_error",
                "_validate_list_result",
            }
        return False

    findings = []
    for node in ast.walk(tree):
        function = functions.get(node, "<module>")
        if isinstance(node, ast.Attribute) and node.attr in RETYPED_HOOKS:
            findings.append(
                BoundaryFinding(
                    filename, "attribute", node.attr, ast.unparse(node.value), node.lineno, function
                )
            )
        elif (
            isinstance(node, ast.Constant)
            and node.value in RETYPED_HOOKS
            and not literal_exempt(node)
        ):
            findings.append(
                BoundaryFinding(filename, "literal", node.value, function, node.lineno, function)
            )
        if isinstance(node, ast.Call):
            name = _call_name(node)
            index = 1 if name in ("getattr", "hasattr", "call_hook") else 0
            known = name in ("getattr", "hasattr", "call_hook", "attrgetter", "methodcaller")
            dynamic = (
                ast.unparse(node.args[0])
                if known
                and len(node.args) > index
                and not (
                    isinstance(node.args[index], ast.Constant)
                    and isinstance(node.args[index].value, str)
                )
                else None
            )
            if dynamic is not None:
                findings.append(
                    BoundaryFinding(filename, "dynamic", name, dynamic, node.lineno, function)
                )
    return findings


def _scanned_files() -> list[Path]:
    root = TESTS_DIR.parent
    adapters = root / "src" / "dataprune" / "adapters"
    present = {
        path.name
        for path in adapters.iterdir()
        if (path.is_file() and path.suffix == ".py")
        or (path.is_dir() and path.name != "__pycache__")
    }
    assert present == BOUNDARY_MODULES | IMPLEMENTATION_MODULES, (
        f"classify adapter modules: {sorted(present ^ (BOUNDARY_MODULES | IMPLEMENTATION_MODULES))}"
    )
    files = []
    for path in sorted((root / "src" / "dataprune").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel.endswith("core/adapter_values.py"):
            continue
        if "/adapters/" in rel and not (path.parent == adapters and path.name in BOUNDARY_MODULES):
            continue
        files.append(path)
    return files


def test_retyped_hooks_are_read_only_by_adapter_values():
    """No scanned module reads a retyped hook in any form."""
    forbidden = {
        "adapter",
        "adapter_instance",
        "usage_provider",
        "schema_provider",
        "lineage_provider",
        "owner_provider",
        "cleanup_list_provider",
        "work.usage_provider",
        "run.adapter_instance",
        "self.usage_provider",
        "self.schema_provider",
        "self.lineage_provider",
        "self.owner_provider",
    }
    assert not [key for key in _RETYPED_NAME_SITES if key[3] in forbidden]
    root = TESTS_DIR.parent
    findings = [
        finding
        for path in _scanned_files()
        for finding in _boundary_findings(
            path.read_text(encoding="utf-8"), path.relative_to(root).as_posix()
        )
    ]
    named = {(f.file, f.rule, f.name, f.expr) for f in findings if f.rule != "dynamic"}
    dynamic = {(f.file, f.function, f.expr) for f in findings if f.rule == "dynamic"}
    assert named == set(_RETYPED_NAME_SITES), (
        f"unlisted: {sorted(named - set(_RETYPED_NAME_SITES))}\n"
        f"stale: {sorted(set(_RETYPED_NAME_SITES) - named)}"
    )
    assert dynamic == set(_DYNAMIC_NAME_SITES), (
        f"unlisted dynamic: {sorted(dynamic - set(_DYNAMIC_NAME_SITES))}\n"
        f"stale dynamic: {sorted(set(_DYNAMIC_NAME_SITES) - dynamic)}"
    )


@pytest.mark.parametrize(
    "source",
    [
        "fn = adapter.get_relation_name\nfn(t)",
        "getattr(adapter, hook_var)(t)",
        'name = "get_relation_name"\ngetattr(adapter, name)(t)',
        'call_hook(adapter, "get_relation_name", t)',
        "type(adapter).get_relation_name(adapter, t)",
        'operator.methodcaller("get_relation_name", t)(adapter)',
        'adapter.__dict__["get_relation_name"](t)',
    ],
)
def test_boundary_checker_flags_planted_bypasses(source):
    assert _boundary_findings(source, "src/dataprune/services/scan.py")


@pytest.mark.parametrize(
    "body",
    [
        "fn = adapter_instance.get_relation_name\n    return fn(table)",
        "return getattr(adapter_instance, name)(table)",
        # A direct probe by literal name, with a default for adapters
        # that do not define the hook.
        'fn = getattr(adapter_instance, "get_relation_name", None)\n'
        "    return fn(table) if callable(fn) else None",
    ],
)
def test_boundary_checker_flags_scan_bypasses(body):
    path = TESTS_DIR.parent / "src" / "dataprune" / "services" / "scan.py"
    source = path.read_text(encoding="utf-8")
    old = "return adapter_values.probe_relation(adapter_instance, table, adapter_name)"
    assert old in source
    findings = _boundary_findings(source.replace(old, body), "src/dataprune/services/scan.py")
    assert [f for f in findings if f.function == "_probe_current_relation"]


def test_adapter_keep_alive_fallback_is_a_view():
    """The single adapter keep-alive wrap point returns a view."""
    from dataprune.adapters.protocols import Known, SourceValue
    from dataprune.core.adapter_values import KeepAliveView
    from dataprune.core.keep_alive.providers import adapter_keep_alive_provider

    class _Adapter:
        def is_keep_alive(self, table: str, column: str) -> SourceValue[bool]:
            return Known(False)

        def get_keep_alive_tags(self, table: str, column: str) -> SourceValue[list]:
            return Known([])

    assert isinstance(adapter_keep_alive_provider(_Adapter(), "fake"), KeepAliveView)
