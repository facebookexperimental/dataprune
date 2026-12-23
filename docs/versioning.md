# Package versioning

The package release line and the adapter contract version are separate
numbers. This document covers the package line; the contract version is
defined in `docs/adapter-protocol.md`.

## Package releases

Releases follow Semantic Versioning (`MAJOR.MINOR.PATCH`).

- Before `1.0`, minor releases may break compatibility. Patch releases fix
  without breaking.
- From `1.0`, breaking changes require a major release, new compatible
  features increment the minor version, and fixes increment the patch
  version.
- Release candidates use PEP 440 pre-release numbering: `X.Y.ZrcN` (for
  example `0.2.0rc1`). A release candidate precedes its final release and
  is not a stable release.
- The version lives in `pyproject.toml`. `dataprune --version` reports the
  installed distribution's version; it never carries its own copy.

## Supported interfaces

DataPrune is a CLI, with a library surface for adapter and notifier
authors. The supported interfaces in 0.1.0 are:

- the CLI: its commands, options, and exit codes;
- the imports listed under
  [Stable imports](adapter-protocol.md#stable-imports);
- the documented JSON outputs:
  [`runs export`](store.md#inspecting-runs),
  [`removal-report --json`](review-workflow.md#removal-report) (with
  its `held` bucket for columns a live hold protects), and
  [`config show --format json`](environment.md#inspecting-the-effective-configuration).

Breaking one of these follows the release policy above. Names the
adapter protocol marks experimental are the exception: they follow
[Experimental](adapter-protocol.md#experimental), even when they
are importable from a listed module. The configuration file
and the stored forms are versioned separately; see the
[configuration reference](configuration.md) and
[Stable stored forms](store.md#stable-stored-forms).

Not supported interfaces, and free to change in any release:
`dataprune.services`, `dataprune.core` beyond the listed imports,
and the wording of the text output on stdout and stderr. Scripts
should use the JSON outputs and the exit codes, never parse text
output or import internal modules.

### How `runs export` evolves

Each exported line is one run record, versioned by its
`record_version`. Check that field rather than assuming a shape:
a field is added or removed only under a new record version, and
DataPrune refuses a record newer than it can read.

The [stable fields](store.md#stable-and-informational-fields) keep
their name and meaning within a record version. Changing one in a
later record version is a deliberate, changelogged break. A stable
field can still gain new guard or stage names, and its free-text
values (warnings, reasons, and errors) are for humans: their
wording is not a contract.

The other exported fields are informational. They are in the export
because the export is the stored record: the digests and
fingerprints DataPrune compares, `evaluated_per_column`, the
adapter's own `adapter_data`, and the retry, resume, and gating
state its readers use. Their shape and values may change without a
breaking-change notice, so do not build on them.

## Adapter contract version

The adapter contract version is a separate integer, `ADAPTER_API_VERSION`
(currently `1`). It changes only when the stable adapter contract
breaks; experimental hooks (`EXPERIMENTAL_HOOKS` in
`docs/adapter-protocol.md`) may change or disappear in a 0.x minor
release without a bump, with a CHANGELOG line for each change. A
package release does not move it, and a contract bump does not by itself
move the package major version.

## Changelog

`CHANGELOG.md` records user-visible changes per release, newest first.
Changes land under a `## [Unreleased]` section at the top of
`CHANGELOG.md`; add the section if there is none. Entries move to a
versioned section when that version ships.
