# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Console-script entry point for the ``dataprune`` command."""

from __future__ import annotations

import signal
import sys

from dataprune._output_guard import install_output_guard


def main() -> None:
    """Run the dataprune command.

    Import the CLI lazily, so a Ctrl-C during startup raises here, where
    it translates to exit 130, instead of surfacing as a traceback from
    the generated script's import line. The handler restores the default
    SIGINT handler, so a further Ctrl-C can still end shutdown code. See
    ``dataprune.cli.main``.
    """
    try:
        # Permanent install: the token is ignored, so the guard
        # stays for the whole process and the group callback's
        # token is a no-op.
        install_output_guard()
        from dataprune.cli.app import main as _cli_main

        _cli_main()
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        sys.exit(130)
