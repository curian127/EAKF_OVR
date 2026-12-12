"""Figure 4: assimilation with fixed observational networks.

Builds the cache ``output/varies_fix_obs.npz`` if it is missing: 45 random
10-site networks, the 4 shifted equidistant networks and the network of the
most frequently selected sites are each assimilated over the whole experiment.

    python scripts/fig4_fixed_networks.py [--save] [--refresh] [--no-show]

The fixed networks use their own inflation (``FIXED_NETWORK_INFLATION``,
1.03 as in the original script), not ``--inflation``.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eakf_tom.cli import finish_figure, parse_args
from eakf_tom.config import N_RANDOM_NETWORKS
from eakf_tom.datasets import build_l96_data
from eakf_tom.experiments import (
    FIXED_NETWORK_INFLATION,
    initial_ensemble,
    mean_after_spinup,
)
from eakf_tom.figures import figure4_fixed_networks
from eakf_tom.io_utils import cached_npz
from eakf_tom.studies import fixed_network_study


def main(argv=None) -> None:
    cfg, args = parse_args(__doc__, argv=argv)

    data = build_l96_data(cfg)
    ens0 = initial_ensemble(cfg, data, cfg.ensemble_size)

    arrays = cached_npz(
        cfg.output_dir / "varies_fix_obs.npz",
        lambda: fixed_network_study(cfg, data, ens0, n_random=N_RANDOM_NETWORKS),
        refresh=cfg.overwrite_cache,
    )

    n_equidistant = data.model_dim // cfg.obs_dim
    print(f"[figure4] fixed networks, inflation {FIXED_NETWORK_INFLATION}")
    print(
        f"[figure4] mean RMSE is {mean_after_spinup(arrays['rmse'][:, -1]):.6f}"
        f", mean RMSS is {mean_after_spinup(arrays['rmss'][:, -1]):.6f}"
    )

    fig = figure4_fixed_networks(
        arrays["rmse"],
        arrays["rmss"],
        delta_t=data.delta_t,
        n_random=N_RANDOM_NETWORKS,
        n_equidistant=n_equidistant,
        n_steps=cfg.n_steps,
    )
    finish_figure(fig, "figure4", cfg, args)


if __name__ == "__main__":
    main()
