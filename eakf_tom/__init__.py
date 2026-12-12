"""Targeted observation with an ensemble adjustment Kalman filter.

Reference
---------
Shen (2026), "Targeted Observation Method using Ensemble Adjustment Kalman
Filter with Localization: Rigorous Derivation".

Package layout
--------------
``config``
    settings and directory layout (:class:`~eakf_tom.config.Config`);
``datasets``
    the Lorenz-96 truth and observation record (:class:`~eakf_tom.datasets.L96Data`);
``lorenz96``
    model, Runge-Kutta stepping and observation operator;
``localization``
    Gaspari-Cohn localization;
``eakf``
    the ensemble adjustment analysis;
``ovr``
    the targeted-observation metrics and the greedy site selection;
``experiments``
    single assimilation runs;
``studies``
    the multi-network and multi-configuration studies;
``figures``
    one function per paper figure;
``io_utils``
    ``.npz`` caching of experiment results.

The runnable experiments live in ``scripts/`` at the repository root.
"""

from . import (
    datasets,
    eakf,
    experiments,
    figures,
    io_utils,
    localization,
    lorenz96,
    ovr,
    studies,
)
from .config import Config, config_from_args
from .datasets import L96Data, build_l96_data
from .experiments import (
    AssimilationRun,
    TargetedRun,
    assimilate_given_sites,
    evaluate_targeted_da,
    greedy_targeted_cycle,
    initial_ensemble,
    no_assimilation_time,
    run_fixed_site_da,
    run_preselected_sites_da,
    run_targeted_da,
    time_fixed_da,
    time_targeted_da,
)
from .studies import (
    compare_localization_matrices,
    fixed_network_study,
    prior_posterior_spread_study,
    targeted_sites_for_localization,
    timing_study,
)

__all__ = [
    "AssimilationRun",
    "Config",
    "L96Data",
    "TargetedRun",
    "assimilate_given_sites",
    "build_l96_data",
    "compare_localization_matrices",
    "config_from_args",
    "datasets",
    "eakf",
    "evaluate_targeted_da",
    "experiments",
    "figures",
    "fixed_network_study",
    "greedy_targeted_cycle",
    "initial_ensemble",
    "io_utils",
    "localization",
    "lorenz96",
    "no_assimilation_time",
    "ovr",
    "prior_posterior_spread_study",
    "run_fixed_site_da",
    "run_preselected_sites_da",
    "run_targeted_da",
    "studies",
    "targeted_sites_for_localization",
    "time_fixed_da",
    "time_targeted_da",
    "timing_study",
]
