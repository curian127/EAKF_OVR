"""Figure 5: what happens when the targeted metric ignores localization.

Builds the cache ``output/adaptive_assim_nolocaltvr.npz`` if it is missing: the
same 1000-step targeted experiment, but every candidate site is ranked with the
unlocalized expression, so the selection is free to exploit spurious ensemble
correlations.

    python scripts/fig5_localization_necessity.py [--save] [--refresh] [--no-show]
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eakf_tom import ovr
from eakf_tom.cli import finish_figure, parse_args
from eakf_tom.config import SPINUP_DISCARD_STEPS
from eakf_tom.datasets import build_l96_data
from eakf_tom.experiments import cached_targeted_run, initial_ensemble
from eakf_tom.figures import figure5_localization_necessity


def unlocalized_metric(ensemble, obs_error_var, localization):
    """Adapter giving the unlocalized metric the three-argument metric signature."""
    return ovr.observation_variance_reduction_nolocal(ensemble, obs_error_var)


def main(argv=None) -> None:
    cfg, args = parse_args(__doc__, argv=argv)

    data = build_l96_data(cfg)
    ens0 = initial_ensemble(cfg, data, cfg.ensemble_size)

    targeted = cached_targeted_run(
        cfg,
        data,
        ens0,
        cache_name="adaptive_assim_nolocaltvr.npz",
        metric=unlocalized_metric,
        store_prior_members=False,
    )
    print(f"[figure5] targeted observation without localization, {cfg.describe()}")
    print(f"[figure5] {targeted.summary()}")

    fig = figure5_localization_necessity(
        targeted.rmse,
        targeted.rmss,
        targeted.metric_values,
        targeted.sites_sorted,
        delta_t=data.delta_t,
        model_dim=data.model_dim,
        window=(SPINUP_DISCARD_STEPS, cfg.n_steps),
    )
    finish_figure(fig, "figure5", cfg, args)


if __name__ == "__main__":
    main()
