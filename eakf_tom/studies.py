"""Composite studies: the experiments that compare whole observation networks.

A single run is handled by :mod:`eakf_tom.experiments`; the studies here run
many of them - random and equidistant networks against the targeted one, the
same prior analysed under different localization matrices, and the wall-clock
cost of fixed against targeted assimilation.
"""

from __future__ import annotations

import numpy as np

from . import eakf, localization as loc, lorenz96, ovr
from .config import Config
from .datasets import L96Data
from .experiments import (
    FIXED_NETWORK_INFLATION,
    MOST_FREQUENT_SITES,
    Metric,
    advance_ensemble,
    assimilate_given_sites,
    greedy_targeted_cycle,
    rms_distance,
    run_fixed_site_da,
    time_fixed_da,
    time_targeted_da,
)

def equidistant_sites(model_dim: int, n_sites: int, offset: int) -> np.ndarray:
    """``n_sites`` sites spaced ``model_dim // n_sites`` apart, shifted by ``offset``."""
    spacing = model_dim // n_sites
    return offset + np.arange(0, model_dim, spacing)


def prior_posterior_spread_study(
    cfg: Config,
    data: L96Data,
    ens0: np.ndarray,
    *,
    n_steps: int = 200,
    obs_dim: int | None = None,
    localization: float | None = None,
    inflation: float | None = None,
    metric: Metric | None = None,
    n_random: int = 45,
    n_equidistant: int = 4,
) -> dict[str, np.ndarray]:
    """Compare the posterior spread and RMSE of several observation networks.

    From one common prior, every cycle is analysed ``n_random`` times with a
    random 10-site network, ``n_equidistant`` times with an equidistant one and
    once with the targeted network; the resulting spread and RMSE are recorded
    against the prior values.

    Returns
    -------
    ``prior_spread``/``prior_rmse`` (one value per cycle) and
    ``posterior_spread``/``posterior_rmse`` (one column per network: the random
    networks first, then the equidistant ones, then the targeted network),
    plus the analysis time series of the targeted run.
    """
    obs_dim = cfg.obs_dim if obs_dim is None else obs_dim
    localization = cfg.localization if localization is None else localization
    inflation = cfg.inflation if inflation is None else inflation
    metric = ovr.observation_variance_reduction if metric is None else metric

    model_dim = data.model_dim
    every_n = data.assim_every_n_steps
    n_cycles = int(np.ceil(n_steps / every_n))
    n_networks = n_random + n_equidistant + 1
    targeted_column = n_networks - 1

    h_matrix = lorenz96.observation_matrix(model_dim)
    loc_matrix = loc.localization_matrix(model_dim, localization)

    prior_spread = np.zeros(n_cycles)
    posterior_spread = np.zeros((n_cycles, n_networks))
    prior_rmse = np.zeros(n_cycles)
    posterior_rmse = np.zeros((n_cycles, n_networks))
    sites_sorted = np.zeros((n_cycles, obs_dim), dtype=int)
    metric_values = np.zeros((n_cycles, obs_dim))
    analysis_mean = np.zeros((n_steps, model_dim))
    analysis_spread = np.zeros((n_steps, model_dim))

    ensemble = ens0
    forecast = np.zeros_like(ensemble)
    for t in range(n_steps):
        forecast = advance_ensemble(ensemble, forecast, data.delta_t, cfg.forcing)

        if t % every_n == 0:
            cycle = t // every_n
            obs = data.obs[cycle]
            truth = data.truth_at(t)
            # The prior mean is kept before inflation: the prior RMSE is the
            # error of the un-inflated forecast, while the inflate-then-assimilate
            # sequence below is what every network sees.
            prior_mean = np.mean(forecast, axis=0)
            forecast = eakf.inflate(forecast, inflation)
            prior_spread[cycle] = np.mean(np.std(forecast, axis=0))
            prior_rmse[cycle] = rms_distance(prior_mean, truth)

            for rep in range(n_random):
                sites = cfg.rng.choice(model_dim, size=obs_dim, replace=False)
                trial = assimilate_given_sites(
                    forecast.copy(), obs, sites, data.obs_error_var, loc_matrix, h_matrix
                )
                posterior_spread[cycle, rep] = np.mean(np.std(trial, axis=0))
                posterior_rmse[cycle, rep] = rms_distance(np.mean(trial, axis=0), truth)

            for k in range(n_equidistant):
                sites = equidistant_sites(model_dim, obs_dim, k)
                trial = assimilate_given_sites(
                    forecast.copy(), obs, sites, data.obs_error_var, loc_matrix, h_matrix
                )
                posterior_spread[cycle, n_random + k] = np.mean(np.std(trial, axis=0))
                posterior_rmse[cycle, n_random + k] = rms_distance(
                    np.mean(trial, axis=0), truth
                )

            forecast, sites, metric_values[cycle] = greedy_targeted_cycle(
                forecast,
                obs,
                data.obs_error_var,
                loc_matrix,
                obs_dim,
                metric,
                h_matrix,
            )
            sites_sorted[cycle] = np.sort(sites)
            posterior_spread[cycle, targeted_column] = np.mean(np.std(forecast, axis=0))
            posterior_rmse[cycle, targeted_column] = rms_distance(
                np.mean(forecast, axis=0), truth
            )

        analysis_mean[t] = np.mean(forecast, axis=0)
        analysis_spread[t] = np.std(forecast, axis=0)
        ensemble = forecast

    return {
        "prior_spread": prior_spread,
        "prior_rmse": prior_rmse,
        "posterior_spread": posterior_spread,
        "posterior_rmse": posterior_rmse,
        "analysis_mean": analysis_mean,
        "analysis_spread": analysis_spread,
        "sites_sorted": sites_sorted,
        "metric_values": metric_values,
    }


def fixed_network_study(
    cfg: Config,
    data: L96Data,
    ens0: np.ndarray,
    *,
    n_steps: int | None = None,
    obs_dim: int | None = None,
    localization: float | None = None,
    inflation: float = FIXED_NETWORK_INFLATION,
    n_random: int = 45,
) -> dict[str, np.ndarray]:
    """Assimilate many fixed networks and record their RMSE and spread time series.

    Columns of the returned arrays: ``n_random`` random networks, the
    ``model_dim // obs_dim`` shifted equidistant networks, and finally the
    network formed by the most frequently selected sites.
    """
    n_steps = cfg.n_steps if n_steps is None else n_steps
    obs_dim = cfg.obs_dim if obs_dim is None else obs_dim
    localization = cfg.localization if localization is None else localization

    model_dim = data.model_dim
    n_equidistant = model_dim // obs_dim
    n_networks = n_random + n_equidistant + 1

    rmse = np.zeros((n_steps, n_networks))
    rmss = np.zeros((n_steps, n_networks))

    def run(sites, column: int) -> None:
        result = run_fixed_site_da(
            cfg,
            data,
            ens0,
            sites,
            inflation=inflation,
            localization=localization,
            n_steps=n_steps,
        )
        rmse[:, column] = result.rmse
        rmss[:, column] = result.rmss

    for j in range(n_random):
        run(cfg.rng.choice(model_dim, size=obs_dim, replace=False), j)
    for j in range(n_equidistant):
        run(equidistant_sites(model_dim, obs_dim, j), n_random + j)
    run(MOST_FREQUENT_SITES, n_networks - 1)

    return {"rmse": rmse, "rmss": rmss}


def targeted_sites_for_localization(
    data: L96Data,
    prior_ensemble: np.ndarray,
    observations: np.ndarray,
    *,
    obs_dim: int,
    localization: float,
    inflation: float,
    metric: Metric | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select targeted sites from one fixed prior ensemble under one localization.

    The prior ensemble is inflated exactly as the assimilation would inflate
    it, then the sites are chosen greedily.  Calling this with the same
    ensemble but different ``localization`` half widths isolates the effect of
    localization on the selection.

    Returns
    -------
    ``(sites, metric_values)``, sites in selection order.
    """
    metric = ovr.observation_variance_reduction if metric is None else metric
    model_dim = data.model_dim
    ensemble = eakf.inflate(prior_ensemble.copy(), inflation)
    loc_matrix = loc.localization_matrix(model_dim, localization)
    h_matrix = lorenz96.observation_matrix(model_dim)
    _, sites, metric_values = greedy_targeted_cycle(
        ensemble,
        observations,
        data.obs_error_var,
        loc_matrix,
        obs_dim,
        metric,
        h_matrix,
    )
    return sites, metric_values


def compare_localization_matrices(
    cfg: Config,
    data: L96Data,
    prior_members: np.ndarray,
    *,
    reference_sites: np.ndarray,
    reference_metric_values: np.ndarray,
    localizations: tuple[float, ...] = (4.0, 16.0),
    reference_localization: float = 8.0,
    n_cycles: int = 10,
    obs_dim: int | None = None,
    inflation: float | None = None,
    metric: Metric | None = None,
) -> dict[str, np.ndarray]:
    """Select sites from the same priors under different localization matrices.

    ``prior_members`` holds the prior ensemble of each cycle of an earlier
    targeted run and ``reference_sites``/``reference_metric_values`` are the
    sites that run selected under ``reference_localization``.  The remaining
    ``localizations`` are evaluated here, and the sets are returned together,
    ordered by increasing half width.

    Returns
    -------
    ``localizations`` (the half widths, in the order of the sets),
    ``sites_set`` and ``metric_values_set``, both
    ``(len(localizations) + 1, n_cycles, obs_dim)``.
    """
    obs_dim = cfg.obs_dim if obs_dim is None else obs_dim
    inflation = cfg.inflation if inflation is None else inflation
    metric = ovr.observation_variance_reduction if metric is None else metric

    order = sorted({float(reference_localization), *(float(c) for c in localizations)})
    sites_set = np.zeros((len(order), n_cycles, obs_dim), dtype=int)
    metric_values_set = np.zeros((len(order), n_cycles, obs_dim))

    for k, half_width in enumerate(order):
        if half_width == float(reference_localization):
            sites_set[k] = reference_sites[:n_cycles]
            metric_values_set[k] = reference_metric_values[:n_cycles]
            continue
        for cycle in range(n_cycles):
            sites, values = targeted_sites_for_localization(
                data,
                prior_members[cycle],
                data.obs[cycle],
                obs_dim=obs_dim,
                localization=half_width,
                inflation=inflation,
                metric=metric,
            )
            sites_set[k, cycle] = sites
            metric_values_set[k, cycle] = values

    return {
        "localizations": np.array(order),
        "sites_set": sites_set,
        "metric_values_set": metric_values_set,
    }


def timing_study(
    cfg: Config,
    data: L96Data,
    ens0: np.ndarray,
    *,
    localization: float | None = None,
    inflation: float | None = None,
    n_obs_max: int = 20,
    n_steps: int | None = None,
) -> dict[str, np.ndarray]:
    """Time the assimilation of 1 to ``n_obs_max`` observations.

    For each observation count the cost of a fixed equidistant network is
    compared with the cost of the targeted selection, which additionally pays
    for recomputing the metric after every single site is assimilated.
    """
    localization = cfg.localization if localization is None else localization
    inflation = cfg.inflation if inflation is None else inflation

    n_obs = np.arange(1, n_obs_max + 1)
    times_fixed = np.zeros(n_obs_max)
    times_targeted = np.zeros(n_obs_max)
    for j, count in enumerate(n_obs):
        times_fixed[j] = time_fixed_da(
            cfg,
            data,
            ens0,
            int(count),
            localization=localization,
            inflation=inflation,
            n_steps=n_steps,
        )
        times_targeted[j] = time_targeted_da(
            cfg,
            data,
            ens0,
            int(count),
            localization=localization,
            inflation=inflation,
            n_steps=n_steps,
        )
    return {"n_obs": n_obs, "times_fixed": times_fixed, "times_targeted": times_targeted}
