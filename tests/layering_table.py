# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One table of layering paths and module names, read by the layering tests.

Every path and module name the layering tests check comes from here, so a
move updates one place. The freshness test in ``test_layering.py`` fails
when a named module, folder, exemption or forbidden name no longer exists,
so a stale entry can never pass vacuously. Values are current paths;
a move updates this table.
"""

from __future__ import annotations

from helpers import TESTS_DIR

REPO_ROOT = TESTS_DIR.parent
DATAPRUNE_ROOT = REPO_ROOT / "src" / "dataprune"
PACKAGE_NAME = "dataprune"

# Folders and files, relative to dataprune/.
ADAPTERS_DIR = "adapters"
CLI_DIR = "cli"
SERVICES_DIR = "services"
CLI_FILE = "cli/app.py"
ENTRY_FILE = "_entry.py"
STORAGE_FILES = ("storage/contracts.py", "storage/keep_alive/contract.py")
SQLITE_STORE_FILE = "storage/sqlite_backend.py"
DBT_ADAPTER_FILE = "adapters/dbt_adapter.py"
CONSOLE_FILE = "cli/output.py"
TRANSITIONS_FILES = ("core/recommendations.py", "services/recommendations.py")

# Dotted module names.
GUARDS_MODULE = "dataprune.core.guards"
ADAPTERS_MODULE = "dataprune.adapters"
# The adapter boundary lives in adapters/: core reaches adapters
# only through the boundary module, its private implementation
# modules, and options.
ADAPTER_BOUNDARY_MODULES = (
    "dataprune.adapters.protocols",
    "dataprune.adapters.options",
    "dataprune.adapters._registry",
    "dataprune.adapters._contract",
    "dataprune.adapters._accessors",
    "dataprune.adapters._seconds_options",
    "dataprune.adapters._values",
)
COMMANDS_MODULE = "dataprune.cli.commands"
# The cli package itself (its __init__ is empty); the app module is separate:
# only _entry.py imports it, while nothing outside cli/ imports the package.
CLI_MODULE = "dataprune.cli"
CLI_APP_MODULE = "dataprune.cli.app"
SQLITE_STORE_MODULE = "dataprune.storage.sqlite_backend"

# Forbidden imported names from any dataprune module: every module
# defines its own `logging.getLogger(__name__)`, never imports
# another module's logger.
FORBIDDEN_IMPORTED_NAMES = frozenset({"logger"})
# No busy entry: busy handling lives in `core/busy.py`, which services
# may import.
# A bare `dataprune.cli` forbids the whole package (the checker matches
# the module and everything below it), so the two submodules need no
# separate entries.
SERVICE_FORBIDDEN_MODULES = (
    "sqlite3",
    "click",
    "rich",
    SQLITE_STORE_MODULE,
    CLI_MODULE,
)

# Print allowlist, dataprune-relative file names, never bare module names: a
# same-named file elsewhere must not inherit the exemption. The guard
# module wraps the streams itself, so reading sys.stdout is its job.
PRINT_ALLOWLIST = ("_output_guard.py",)

# Named module groups for the import matrix below.
STORAGE_CONTRACTS = (
    "dataprune.storage.contracts",
    "dataprune.storage.keep_alive.contract",
)
STORAGE_IMPLEMENTATIONS = (
    "dataprune.storage.sqlite_backend",
    "dataprune.storage.sqlite_decisions",
    "dataprune.storage.sqlite_schema",
)

# Per-folder import rules: (scope, allows, denies).
# A scope is an exact dotted module, or a folder prefix ending in ".".
# An allow/deny entry is an exact dotted module, or a folder prefix
# ending in "." (which also matches the folder's own package). Denies
# override allows. The most specific scope wins: an exact scope beats a
# folder scope, and among folders the longest prefix wins.
IMPORT_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    # cli/app.py: composition root, anything.
    ("dataprune.cli.app", ("dataprune.",), ()),
    # cli/commands/: cli/ except app; services/; core/; storage contracts;
    # adapter boundary; notifiers/builtins.py.
    (
        "dataprune.cli.commands.",
        (
            "dataprune.cli.",
            "dataprune.services.",
            "dataprune.core.",
            *STORAGE_CONTRACTS,
            *ADAPTER_BOUNDARY_MODULES,
            "dataprune.notifiers.builtins",
        ),
        ("dataprune.cli.app",),
    ),
    # cli/commands/config_show.py: the same, plus the shared
    # error base for the config-show refusal.
    (
        "dataprune.cli.commands.config_show",
        (
            "dataprune.cli.",
            "dataprune.services.",
            "dataprune.core.",
            *STORAGE_CONTRACTS,
            *ADAPTER_BOUNDARY_MODULES,
            "dataprune.notifiers.builtins",
            "dataprune.errors",
        ),
        ("dataprune.cli.app",),
    ),
    # cli/commands/_emit_context.py: the same, plus the shared error
    # base for the run-selection refusal.
    (
        "dataprune.cli.commands._emit_context",
        (
            "dataprune.cli.",
            "dataprune.services.",
            "dataprune.core.",
            *STORAGE_CONTRACTS,
            *ADAPTER_BOUNDARY_MODULES,
            "dataprune.notifiers.builtins",
            "dataprune.errors",
        ),
        ("dataprune.cli.app",),
    ),
    # Other cli/ modules: the same, minus cli/commands/.
    (
        "dataprune.cli.",
        (
            "dataprune.cli.",
            "dataprune.services.",
            "dataprune.core.",
            *STORAGE_CONTRACTS,
            *ADAPTER_BOUNDARY_MODULES,
            "dataprune.notifiers.builtins",
            "dataprune._output_guard",
        ),
        ("dataprune.cli.app", "dataprune.cli.commands."),
    ),
    # services/: services/, core/, storage contracts, adapter boundary.
    # The adapter boundary holds only pure, name-keyed accessors: the
    # scan service reads them, never a concrete adapter.
    (
        "dataprune.services.",
        (
            "dataprune.services.",
            "dataprune.core.",
            *STORAGE_CONTRACTS,
            *ADAPTER_BOUNDARY_MODULES,
        ),
        (),
    ),
    # services/errors.py: the same, plus the shared error base for
    # the decision error family.
    (
        "dataprune.services.errors",
        (
            "dataprune.services.",
            "dataprune.core.",
            *STORAGE_CONTRACTS,
            *ADAPTER_BOUNDARY_MODULES,
            "dataprune.errors",
        ),
        (),
    ),
    # core/: core/, adapter boundary, storage contracts.
    (
        "dataprune.core.",
        ("dataprune.core.", *ADAPTER_BOUNDARY_MODULES, *STORAGE_CONTRACTS),
        (),
    ),
    # core/runs.py: the same, plus the shared error base for the
    # stored-run, record and evidence error families.
    (
        "dataprune.core.runs",
        (
            "dataprune.core.",
            *ADAPTER_BOUNDARY_MODULES,
            *STORAGE_CONTRACTS,
            "dataprune.errors",
        ),
        (),
    ),
    # core/recommendations.py, core/expiry.py,
    # core/keep_alive/holds.py and core/emit/ddl.py: the same,
    # plus the shared error base for the transition, expiry,
    # rekey and unsafe-output error families.
    (
        "dataprune.core.recommendations",
        (
            "dataprune.core.",
            *ADAPTER_BOUNDARY_MODULES,
            *STORAGE_CONTRACTS,
            "dataprune.errors",
        ),
        (),
    ),
    (
        "dataprune.core.expiry",
        (
            "dataprune.core.",
            *ADAPTER_BOUNDARY_MODULES,
            *STORAGE_CONTRACTS,
            "dataprune.errors",
        ),
        (),
    ),
    (
        "dataprune.core.keep_alive.holds",
        (
            "dataprune.core.",
            *ADAPTER_BOUNDARY_MODULES,
            *STORAGE_CONTRACTS,
            "dataprune.errors",
        ),
        (),
    ),
    (
        "dataprune.core.emit.ddl",
        (
            "dataprune.core.",
            *ADAPTER_BOUNDARY_MODULES,
            *STORAGE_CONTRACTS,
            "dataprune.errors",
        ),
        (),
    ),
    # Storage contracts: core/, adapter boundary.
    (
        "dataprune.storage.contracts",
        ("dataprune.core.", *ADAPTER_BOUNDARY_MODULES),
        (),
    ),
    (
        "dataprune.storage.keep_alive.contract",
        ("dataprune.core.", "dataprune.errors", *ADAPTER_BOUNDARY_MODULES),
        (),
    ),
    # Storage implementations: core/, storage contracts, adapter boundary.
    # Importable only via the rows that allow them (cli/app.py) —
    # the matrix enforces the inbound rule through the outbound rows.
    (
        "dataprune.storage.sqlite_backend",
        (
            "dataprune.core.",
            *STORAGE_CONTRACTS,
            *ADAPTER_BOUNDARY_MODULES,
            "dataprune.storage.sqlite_decisions",
            "dataprune.storage.sqlite_schema",
        ),
        (),
    ),
    (
        "dataprune.storage.sqlite_decisions",
        ("dataprune.core.", *STORAGE_CONTRACTS, *ADAPTER_BOUNDARY_MODULES),
        (),
    ),
    (
        "dataprune.storage.sqlite_schema",
        ("dataprune.core.", *STORAGE_CONTRACTS, *ADAPTER_BOUNDARY_MODULES),
        (),
    ),
    # Adapter boundary: core/models.py and each other, plus
    # core/types.py for private seconds options. The private implementation
    # modules share the boundary row:
    # they are the boundary, split for size, not adapter-side.
    (
        "dataprune.adapters.protocols",
        ("dataprune.core.models", *ADAPTER_BOUNDARY_MODULES),
        (),
    ),
    (
        "dataprune.adapters._registry",
        ("dataprune.core.models", *ADAPTER_BOUNDARY_MODULES),
        (),
    ),
    (
        "dataprune.adapters._contract",
        ("dataprune.core.models", "dataprune.errors", *ADAPTER_BOUNDARY_MODULES),
        (),
    ),
    (
        "dataprune.adapters._accessors",
        ("dataprune.core.models", *ADAPTER_BOUNDARY_MODULES),
        (),
    ),
    (
        "dataprune.adapters._seconds_options",
        ("dataprune.core.types", *ADAPTER_BOUNDARY_MODULES),
        (),
    ),
    (
        "dataprune.adapters.options",
        ("dataprune.core.models", *ADAPTER_BOUNDARY_MODULES),
        (),
    ),
    # Other adapters/: adapters/, core/models.py, core/text.py, the
    # leaf core/types.py for constructor checks and private seconds,
    # and the leaf core/clock.py for the warehouse clock-skew guard.
    (
        "dataprune.adapters.",
        (
            "dataprune.adapters.",
            "dataprune.core.models",
            "dataprune.core.text",
            "dataprune.core.types",
            "dataprune.core.clock",
        ),
        (),
    ),
    # notifiers/: notifiers/, core/models.py, core/config.py,
    # core/evidence.py, core/text.py, the shared error base.
    (
        "dataprune.notifiers.",
        (
            "dataprune.notifiers.",
            "dataprune.core.models",
            "dataprune.core.config",
            "dataprune.core.evidence",
            "dataprune.core.text",
            "dataprune.errors",
        ),
        (),
    ),
    # _entry.py: cli/app.py, only inside main() (enforced in the checker).
    ("dataprune._entry", ("dataprune.cli.app",), ()),
    # The output guard: the character model only; imported by
    # _entry.py (see exemption E2) and cli/output.py.
    ("dataprune._output_guard", ("dataprune.core.text",), ()),
    # The shared error base: imports nothing; imported by the
    # error families' home modules.
    ("dataprune.errors", (), ()),
    # __main__.py: the `python -m dataprune` wrapper imports only _entry.
    ("dataprune.__main__", ("dataprune._entry",), ()),
    # Package inits with no rule of their own: no dataprune.* imports.
    ("dataprune", (), ()),
    ("dataprune.storage", (), ()),
    ("dataprune.storage.keep_alive", (), ()),
)

# Exemptions: exact (importer module, imported module) edges allowed
# despite the rules. Each entry must still hold, so the list cannot go
# stale, and a use outside the list is a violation.
EXEMPTIONS: tuple[tuple[str, str], ...] = (
    # E2: _entry.py installs the output guard before importing
    # cli/app.py, so import-time code is covered too. The guard
    # module owns no dataprune.cli imports.
    ("dataprune._entry", "dataprune._output_guard"),
)
