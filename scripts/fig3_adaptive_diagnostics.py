"""Figure 3: which sites the targeted run selected, and how often.

Uses the cache ``output/adaptive_assim.npz``; it is rebuilt on the fly if it is
missing, so this script can also be run on its own.

    python scripts/fig3_adaptive_diagnostics.py [--save] [--refresh] [--no-show]
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eakf_tom.cli import finish_figure, parse_args
from eakf_tom.datasets import build_l96_data
from eakf_tom.experiments import cached_targeted_run, initial_ensemble
from eakf_tom.figures import figure3_adaptive_diagnostics


def main(argv=None) -> None:
    cfg, args = parse_args(__doc__, argv=argv)

    data = build_l96_data(cfg)
    ens0 = initial_ensemble(cfg, data, cfg.ensemble_size)
    targeted = cached_targeted_run(cfg, data, ens0)

    print(f"[figure3] targeted observation, {cfg.describe()}")
    print(f"[figure3] {targeted.summary()}")

    fig = figure3_adaptive_diagnostics(
        targeted.prior_spread,
        targeted.sites_sorted,
        targeted.metric_values,
        model_dim=data.model_dim,
        delta_t=data.delta_t,
        every_n_steps=data.assim_every_n_steps,
        n_steps=cfg.n_steps,
    )
    finish_figure(fig, "figure3", cfg, args)


if __name__ == "__main__":
    main()
