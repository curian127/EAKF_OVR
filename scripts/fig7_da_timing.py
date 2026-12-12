"""Figure 7: cost of fixed against targeted assimilation.

For each localization half width, the assimilation of 1 to 20 observations is
timed twice: with a fixed equidistant network and with the targeted selection.
Results are cached in ``output/run_timesLoc<c>.npz``, one file per half width.

    python scripts/fig7_da_timing.py [--localizations 4 8 16] [--save]

The original script only produced the file for ``c = 16`` and expected the
other two to be created by editing the script; here every half width of the
figure is produced in one call.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

from eakf_tom.cli import finish_figure, parse_args
from eakf_tom.config import NO_DA_TIME_REFERENCE
from eakf_tom.datasets import build_l96_data
from eakf_tom.experiments import initial_ensemble, no_assimilation_time
from eakf_tom.figures import figure7_da_timing
from eakf_tom.io_utils import cached_npz
from eakf_tom.studies import timing_study

#: Ratio corrections kept from the original script: it overwrote the first
#: entry of the c = 8 ratio series with 1.56.
RATIO_FIXUPS = {8.0: (0, 1.56)}


def extra_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--localizations",
        type=float,
        nargs="+",
        default=[4.0, 8.0, 16.0],
        help="localization half widths, one subplot each",
    )
    parser.add_argument(
        "--n-obs-max",
        type=int,
        default=20,
        help="largest number of assimilated observations",
    )


def main(argv=None) -> None:
    cfg, args = parse_args(__doc__, extra=extra_options, argv=argv)

    data = build_l96_data(cfg)
    ens0 = initial_ensemble(cfg, data, cfg.ensemble_size)

    control = no_assimilation_time(cfg, data, ens0)
    print(
        f"[figure7] no-assimilation control took {control:.3f} s on this machine; "
        f"the ratio below uses the recorded reference {NO_DA_TIME_REFERENCE} s"
    )

    panels = []
    for localization in args.localizations:
        arrays = cached_npz(
            cfg.output_dir / f"run_timesLoc{localization:g}.npz",
            lambda localization=localization: timing_study(
                cfg,
                data,
                ens0,
                localization=localization,
                n_obs_max=args.n_obs_max,
            ),
            refresh=cfg.overwrite_cache,
        )
        print(
            f"[figure7] c = {localization:g}: "
            f"{arrays['times_targeted'][-1]:.3f} s targeted against "
            f"{arrays['times_fixed'][-1]:.3f} s fixed at "
            f"{int(arrays['n_obs'][-1])} observations"
        )
        panels.append(
            (
                localization,
                arrays["n_obs"],
                arrays["times_fixed"],
                arrays["times_targeted"],
            )
        )

    fig = figure7_da_timing(panels, ratio_fixups=RATIO_FIXUPS)
    finish_figure(fig, "figure7", cfg, args)


if __name__ == "__main__":
    main()
