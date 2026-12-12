"""Figure 2: the targeted sites in selection order and in ascending order.

Builds the cache ``output/adaptive_assim.npz`` (the 1000-step targeted
experiment that figures 2 and 3 build on) if it is missing, then
assimilates exactly those sites again in ascending order, which changes the
order of the sequential updates without changing the network.

    python scripts/fig2_observation_order.py [--save] [--refresh] [--no-show]
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eakf_tom.cli import finish_figure, parse_args
from eakf_tom.config import SPINUP_DISCARD_STEPS
from eakf_tom.datasets import build_l96_data
from eakf_tom.experiments import (
    cached_targeted_run,
    initial_ensemble,
    run_preselected_sites_da,
)
from eakf_tom.figures import figure2_observation_order


def main(argv=None) -> None:
    cfg, args = parse_args(__doc__, argv=argv)

    data = build_l96_data(cfg)
    ens0 = initial_ensemble(cfg, data, cfg.ensemble_size)

    targeted = cached_targeted_run(cfg, data, ens0)
    print(f"[figure2] targeted observation, {cfg.describe()}")
    print(f"[figure2] {targeted.summary()}")

    reordered = run_preselected_sites_da(
        cfg, data, ens0, targeted.sites_sorted
    )
    print("[figure2] same sites assimilated in ascending order")
    print(f"[figure2] {reordered.summary()}")
    print(f"[figure2] re-ordered run took {reordered.elapsed_seconds:.2f} s")

    fig = figure2_observation_order(
        targeted.rmse,
        targeted.rmss,
        reordered.rmse,
        reordered.rmss,
        delta_t=data.delta_t,
        window=(SPINUP_DISCARD_STEPS, cfg.n_steps),
    )
    finish_figure(fig, "figure2", cfg, args)


if __name__ == "__main__":
    main()
