"""Shared command-line interface for the scripts in ``scripts/``.

Every script accepts the same option set, so a run can be reproduced with the
same flags anywhere:

``--case-dir``
    directory holding ``DATA/``, ``INITENS/``, ``output/`` and ``figure/``
    (default: the repository root);
``--refresh``
    recompute the cached results even if the ``.npz`` file exists;
``--save``
    write the figure to ``figure/<name>.pdf``;
``--no-show``
    keep the figure window closed (useful together with ``--save``);
plus the model and assimilation settings of :class:`~eakf_tom.config.Config`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import Config, config_from_args
from .figures import save_figure


def add_common_options(parser: argparse.ArgumentParser) -> None:
    """Add the options every script shares."""
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=None,
        help="directory holding DATA/, INITENS/, output/ and figure/ "
        "(default: repository root)",
    )
    parser.add_argument(
        "--refresh",
        dest="refresh_cache",
        action="store_true",
        help="recompute and overwrite cached results",
    )
    parser.add_argument(
        "--refresh-data",
        dest="refresh_data",
        action="store_true",
        help="also regenerate DATA/ and INITENS/, overwriting the cached truth, "
        "observations and initial ensembles",
    )
    parser.add_argument(
        "--save", action="store_true", help="write the figure to figure/<name>.pdf"
    )
    parser.add_argument(
        "--no-show", action="store_true", help="do not open a figure window"
    )

    settings = parser.add_argument_group("model and assimilation settings")
    settings.add_argument("--model-dim", type=int, default=None)
    settings.add_argument("--delta-t", type=float, default=None)
    settings.add_argument("--forcing", type=float, default=None)
    settings.add_argument("--assim-every-n-steps", type=int, default=None)
    settings.add_argument("--ensemble-size", type=int, default=None)
    settings.add_argument("--localization", type=float, default=None)
    settings.add_argument("--inflation", type=float, default=None)
    settings.add_argument("--obs-dim", type=int, default=None)
    settings.add_argument("--n-steps", type=int, default=None)
    settings.add_argument("--numpy-seed", type=int, default=None)


def parse_args(
    description: str, *, extra=None, argv=None
) -> tuple[Config, argparse.Namespace]:
    """Parse the command line, returning the configuration and raw arguments.

    Parameters
    ----------
    description
        Usually the script's docstring, shown as ``--help``.
    extra
        Optional callable adding script-specific options to the parser.
    argv
        Argument list to parse instead of ``sys.argv``.
    """
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_common_options(parser)
    if extra is not None:
        extra(parser)
    args = parser.parse_args(argv)
    return config_from_args(args), args


def finish_figure(fig, name: str, cfg: Config, args: argparse.Namespace) -> None:
    """Save the figure when ``--save`` was given, then show it unless ``--no-show``."""
    if args.save:
        save_figure(fig, cfg.figure_dir / f"{name}.pdf")
    if not args.no_show:
        import matplotlib.pyplot as plt

        plt.show()
