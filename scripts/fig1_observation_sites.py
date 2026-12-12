"""Figure 1: random, equidistant and targeted sites in the 200-step pilot run.

Builds the cache ``output/prior_posterior_spread.npz`` if it is missing, then
draws the figure: from one common prior, each analysis cycle is repeated with
45 random 10-site networks, 4 equidistant networks and the targeted network,
and their posterior spread and RMSE are collected.

    python scripts/fig1_observation_sites.py [--save] [--refresh] [--no-show]

The pilot length (``PILOT_STEPS``) is fixed at 200 steps and is independent of
``--n-steps``, which controls the length of the other experiments.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eakf_tom.cli import finish_figure, parse_args
from eakf_tom.config import N_EQUIDISTANT_OFFSETS, N_RANDOM_NETWORKS
from eakf_tom.datasets import build_l96_data
from eakf_tom.experiments import (
    analysis_rmse,
    analysis_rmss,
    initial_ensemble,
    mean_after_spinup,
)
from eakf_tom.figures import figure1_observation_sites
from eakf_tom.io_utils import cached_npz
from eakf_tom.studies import prior_posterior_spread_study

#: Length of the pilot experiment in model steps (the original used 200).
PILOT_STEPS = 200


def main(argv=None) -> None:
    cfg, args = parse_args(__doc__, argv=argv)

    data = build_l96_data(cfg)
    ens0 = initial_ensemble(cfg, data, cfg.ensemble_size)

    arrays = cached_npz(
        cfg.output_dir / "prior_posterior_spread.npz",
        lambda: prior_posterior_spread_study(
            cfg,
            data,
            ens0,
            n_steps=PILOT_STEPS,
            n_random=N_RANDOM_NETWORKS,
            n_equidistant=N_EQUIDISTANT_OFFSETS,
        ),
        refresh=cfg.overwrite_cache,
    )

    rmse = analysis_rmse(arrays["analysis_mean"], data.truth)
    rmss = analysis_rmss(arrays["analysis_spread"])
    print(f"[figure1] {cfg.describe()}")
    print(f"[figure1] mean RMSE is {mean_after_spinup(rmse):.6f}")
    print(f"[figure1] mean RMSS is {mean_after_spinup(rmss):.6f}")

    fig = figure1_observation_sites(
        arrays["prior_spread"],
        arrays["posterior_spread"],
        arrays["prior_rmse"],
        arrays["posterior_rmse"],
        delta_t=data.delta_t,
        n_random=N_RANDOM_NETWORKS,
        n_equidistant=N_EQUIDISTANT_OFFSETS,
    )
    finish_figure(fig, "figure1", cfg, args)


if __name__ == "__main__":
    main()
