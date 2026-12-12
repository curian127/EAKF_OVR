"""Figure 6: the sites different localization matrices select from one prior.

A short reference run collects the prior ensemble of each analysis cycle; the
same prior is then analysed under several localization half widths, so the five
panels show how the selection changes with ``c`` while everything else is held
fixed.  The result is cached in ``output/diff_loc_results.npz``.

    python scripts/fig6_localization_comparison.py [--localizations 4 16] [--save]

The reference run itself is cheap and deterministic, so it is repeated on every
call rather than cached.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

from eakf_tom.cli import finish_figure, parse_args
from eakf_tom.datasets import build_l96_data
from eakf_tom.experiments import initial_ensemble, run_targeted_da
from eakf_tom.figures import figure6_localization_sites
from eakf_tom.io_utils import cached_npz
from eakf_tom.studies import compare_localization_matrices

#: Length of the reference run that collects the priors (the original used 100 steps).
REFERENCE_STEPS = 100

#: Number of reference analysis cycles used for the panels and the bars.
CYCLES_USED = 10

#: First cycle drawn in the top panel; the five panels show cycles 5 to 9.
FIRST_PANEL_CYCLE = 5


def extra_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--localizations",
        type=float,
        nargs="+",
        default=[4.0, 16.0],
        help="localization half widths to compare against --localization",
    )


def main(argv=None) -> None:
    cfg, args = parse_args(__doc__, extra=extra_options, argv=argv)

    data = build_l96_data(cfg)
    ens0 = initial_ensemble(cfg, data, cfg.ensemble_size)

    # Prior ensemble of every cycle, inflated only when the sites are chosen.
    reference = run_targeted_da(
        cfg,
        data,
        ens0,
        n_steps=REFERENCE_STEPS,
        spread_scope="assim_only",
        spread_stage="post_inflation",
        store_prior_members=True,
    )

    arrays = cached_npz(
        cfg.output_dir / "diff_loc_results.npz",
        lambda: compare_localization_matrices(
            cfg,
            data,
            reference.prior_members,
            reference_sites=reference.sites_order,
            reference_metric_values=reference.metric_values,
            localizations=tuple(args.localizations),
            n_cycles=CYCLES_USED,
        ),
        refresh=cfg.overwrite_cache,
    )
    print(f"[figure6] site selection under c = {arrays['localizations']}")

    fig = figure6_localization_sites(
        reference.prior_spread,
        arrays["metric_values_set"],
        arrays["sites_set"],
        model_dim=data.model_dim,
        localizations=arrays["localizations"],
        first_cycle=FIRST_PANEL_CYCLE,
    )
    finish_figure(fig, "figure6", cfg, args)


if __name__ == "__main__":
    main()
