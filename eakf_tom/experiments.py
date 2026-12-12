"""Data-assimilation runs driven by the Lorenz-96 model.

Each function here performs one complete assimilation experiment and returns
its diagnostics; :mod:`eakf_tom.figures` draws the figures from those arrays
and the scripts in ``scripts/`` handle the ``.npz`` caches.

Two observation-selection strategies appear throughout:

targeted
    the ``obs_dim`` sites maximizing the OVR metric are selected one at a time,
    each site being assimilated before the next one is chosen
    (:func:`greedy_targeted_cycle`);
prescribed
    the sites are fixed in advance - a random network, an equidistant network,
    or the network a targeted run selected earlier
    (:func:`assimilate_given_sites`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import eakf, lorenz96, localization as loc, ovr
from .config import SPINUP_DISCARD_STEPS, Config
from .datasets import L96Data
from .io_utils import cached_npz, load_npz, save_npz

#: Signature of a selection metric: ``(ensemble, obs_error_var, localization)``
#: ``-> (model_dim,)`` array of values, one per candidate site.
Metric = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]

#: Network formed by the sites selected most often in the targeted run.  The
#: original script hard-coded this list for the fixed-network comparison.
MOST_FREQUENT_SITES = np.array([4, 8, 10, 17, 22, 25, 27, 37, 38, 39])

#: Inflation of the fixed-observation-network study.  The original script
#: hard-coded 1.03 there, unlike the 1.10 of the targeted runs.
FIXED_NETWORK_INFLATION = 1.03


# ---------------------------------------------------------------------------
# shared numeric helpers
# ---------------------------------------------------------------------------
def mean_after_spinup(values: np.ndarray, discard: int = SPINUP_DISCARD_STEPS) -> float:
    """Mean of ``values`` after discarding ``discard`` steps of spin-up.

    When the run is shorter than the discarded period the mean of the whole
    record is returned; the original script's ``RMSE[200::]`` slice silently
    produced ``nan`` in that case.
    """
    if values.size <= discard:
        return float(np.mean(values))
    return float(np.mean(values[discard:]))


def rms_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Root-mean-square distance between two state vectors."""
    return float(np.sqrt(np.mean(np.square(a - b))))


def analysis_rmse(analysis_mean: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per-step RMSE of an analysis-mean time series against the truth."""
    n_steps = analysis_mean.shape[0]
    return np.sqrt(np.mean(np.square(analysis_mean - truth[:n_steps]), axis=1))


def analysis_rmss(analysis_spread: np.ndarray) -> np.ndarray:
    """Per-step root-mean-square of the analysis spread."""
    return np.sqrt(np.mean(np.square(analysis_spread), axis=1))


def advance_ensemble(
    ensemble: np.ndarray,
    forecast: np.ndarray,
    delta_t: float,
    forcing: float,
) -> np.ndarray:
    """Step every member of ``ensemble`` by ``delta_t``, writing into ``forecast``.

    The caller alternates between two buffers as the original script did, so
    the analysis of one cycle is the initial condition of the next.
    """
    for n in range(ensemble.shape[0]):
        forecast[n] = lorenz96.l96_step(ensemble[n], delta_t, forcing)
    return forecast


# ---------------------------------------------------------------------------
# initial ensemble
# ---------------------------------------------------------------------------
def initial_ensemble(cfg: Config, data: L96Data, ensemble_size: int) -> np.ndarray:
    """Initial ensemble of ``ensemble_size`` members, cached per ensemble size.

    A missing cache is generated from a 1000-step control integration started
    one standard deviation away from the truth, taking the last
    ``ensemble_size`` steps as members - this is how the original script built
    the ensemble it later saved under ``INITENS/L96_InitialEns{N}.npz``.
    """
    path = cfg.init_ens_dir / f"L96_InitialEns{ensemble_size}.npz"
    if path.exists() and not cfg.refresh_data:
        print(f"[init] loaded initial ensemble from {path}")
        return load_npz(path)["E0"]

    control = np.zeros((cfg.n_steps, data.model_dim))
    control[0] = data.x0 + cfg.rng.normal(size=data.model_dim)
    for j in range(control.shape[0] - 1):
        control[j + 1] = lorenz96.l96_step(control[j], data.delta_t, cfg.forcing)
    ensemble = control[control.shape[0] - ensemble_size :]

    save_npz(path, {"E0": ensemble})
    print(f"[init] generated initial ensemble in {path}")
    return ensemble


# ---------------------------------------------------------------------------
# analysis cycles
# ---------------------------------------------------------------------------
def assimilate_given_sites(
    ensemble: np.ndarray,
    observations: np.ndarray,
    sites,
    obs_error_var: np.ndarray,
    localization: np.ndarray,
    h_matrix: np.ndarray,
) -> np.ndarray:
    """Assimilate a prescribed list of observation sites, in place.

    Every observation is applied to the ensemble left by the previous one, so
    the outcome depends on the order of ``sites``.
    """
    for site in sites:
        ensemble = eakf.eakf_analysis_1obs(
            ensemble,
            observations[site],
            obs_error_var[site],
            h_matrix[site],
            localization[:, site],
        )
    return ensemble


def greedy_targeted_cycle(
    ensemble: np.ndarray,
    observations: np.ndarray,
    obs_error_var: np.ndarray,
    localization: np.ndarray,
    obs_dim: int,
    metric: Metric,
    h_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select and assimilate ``obs_dim`` sites, each maximizing the metric.

    The metric is recomputed on the ensemble that the previous site left
    behind, which is what makes the selection "targeted": the next site is
    ranked against the current analysis, not against the prior.

    Returns
    -------
    ``(ensemble, sites, metric_values)`` with ``sites`` in selection order.
    """
    sites = []
    metric_values = np.zeros(obs_dim)
    for i in range(obs_dim):
        values = metric(ensemble, obs_error_var, localization)
        best, site = ovr.max_ovr_site(values, sites)
        sites.append(site)
        metric_values[i] = best
        ensemble = eakf.eakf_analysis_1obs(
            ensemble,
            observations[site],
            obs_error_var[site],
            h_matrix[site],
            localization[:, site],
        )
    return ensemble, np.array(sites, dtype=int), metric_values


# ---------------------------------------------------------------------------
# targeted assimilation
# ---------------------------------------------------------------------------
@dataclass
class TargetedRun:
    """Diagnostics of an assimilation run whose sites are chosen by the metric."""

    #: Analysis ensemble mean per model step, ``(n_steps, model_dim)``.
    analysis_mean: np.ndarray
    #: Analysis ensemble spread per model step, ``(n_steps, model_dim)``.
    analysis_spread: np.ndarray
    #: Per-step RMSE of the analysis mean against the truth.
    rmse: np.ndarray
    #: Per-step root-mean-square analysis spread.
    rmss: np.ndarray
    #: Ensemble at the end of the run.
    ensemble: np.ndarray
    #: Site indices in ascending order, ``(n_cycles, obs_dim)``.
    sites_sorted: np.ndarray
    #: Site indices in the order they were assimilated, ``(n_cycles, obs_dim)``.
    sites_order: np.ndarray
    #: Metric value of each selected site, ``(n_cycles, obs_dim)``.
    metric_values: np.ndarray
    #: Prior ensemble of each cycle, ``(n_cycles, N, model_dim)``, if stored.
    prior_members: np.ndarray | None = None
    #: Spread recorded before the analysis; layout set by ``spread_scope``.
    prior_spread: np.ndarray | None = None
    elapsed_seconds: float = 0.0

    def summary(self) -> str:
        """Mean RMSE and spread over the run, ignoring spin-up."""
        return (
            f"mean RMSE is {mean_after_spinup(self.rmse):.6f}\n"
            f"mean RMSS is {mean_after_spinup(self.rmss):.6f}"
        )

    def cache_arrays(self) -> dict[str, np.ndarray]:
        """Arrays written to the ``adaptive_assim``-style cache files."""
        arrays = {
            "analysis_mean": self.analysis_mean,
            "analysis_spread": self.analysis_spread,
            "rmse": self.rmse,
            "rmss": self.rmss,
            "ensemble": self.ensemble,
            "sites_sorted": self.sites_sorted,
            "sites_order": self.sites_order,
            "metric_values": self.metric_values,
        }
        if self.prior_spread is not None:
            arrays["prior_spread"] = self.prior_spread
        if self.prior_members is not None:
            arrays["prior_members"] = self.prior_members
        return arrays

    @classmethod
    def from_cache(cls, arrays: dict[str, np.ndarray]) -> "TargetedRun":
        """Rebuild a run from arrays written by :meth:`cache_arrays`."""
        return cls(
            analysis_mean=arrays["analysis_mean"],
            analysis_spread=arrays["analysis_spread"],
            rmse=arrays["rmse"],
            rmss=arrays["rmss"],
            ensemble=arrays["ensemble"],
            sites_sorted=arrays["sites_sorted"],
            sites_order=arrays.get("sites_order"),
            metric_values=arrays["metric_values"],
            prior_members=arrays.get("prior_members"),
            prior_spread=arrays.get("prior_spread"),
        )


def run_targeted_da(
    cfg: Config,
    data: L96Data,
    ens0: np.ndarray,
    *,
    n_steps: int | None = None,
    obs_dim: int | None = None,
    localization: float | None = None,
    inflation: float | None = None,
    metric: Metric | None = None,
    spread_scope: str | None = "every_step",
    spread_stage: str = "pre_inflation",
    store_prior_members: bool = False,
) -> TargetedRun:
    """Assimilate the truth with sites selected by the metric, cycle after cycle.

    Parameters
    ----------
    cfg, data, ens0
        Configuration, dataset and initial ensemble, ``(N, model_dim)``.
    n_steps
        Number of model steps, defaulting to ``cfg.n_steps``.  An analysis is
        performed every ``data.assim_every_n_steps`` steps.
    obs_dim, localization, inflation, metric
        Overrides of the corresponding configuration entries; the metric
        defaults to the localized OVR.
    spread_scope
        How the pre-analysis ensemble spread is recorded:

        ``"every_step"``
            one row per model step, ``(n_steps, model_dim)``;
        ``"assim_only"``
            one row per analysis cycle, ``(n_cycles, model_dim)``;
        ``None``
            not recorded.

        The experiments use ``"every_step"`` for the targeted and
        "no localization" runs (their spread record is a time series) and
        ``"assim_only"`` for the study that compares localization matrices
        (its spread record is one prior variance per cycle).
    spread_stage
        ``"pre_inflation"`` records the spread before prior inflation,
        ``"post_inflation"`` after it.  The three experiments of the paper use
        different combinations of these two stages, faithfully reproduced here.
    store_prior_members
        Also keep the prior ensemble of every cycle, which the
        localization-comparison study needs as a common starting point.

    Returns
    -------
    A :class:`TargetedRun`.
    """
    n_steps = cfg.n_steps if n_steps is None else n_steps
    obs_dim = cfg.obs_dim if obs_dim is None else obs_dim
    localization = cfg.localization if localization is None else localization
    inflation = cfg.inflation if inflation is None else inflation
    metric = ovr.observation_variance_reduction if metric is None else metric

    model_dim = data.model_dim
    delta_t = data.delta_t
    every_n = data.assim_every_n_steps
    n_cycles = int(np.ceil(n_steps / every_n))
    member_count = ens0.shape[0]

    h_matrix = lorenz96.observation_matrix(model_dim)
    loc_matrix = loc.localization_matrix(model_dim, localization)

    if spread_scope == "every_step":
        prior_spread = np.zeros((n_steps, model_dim))
    elif spread_scope == "assim_only":
        prior_spread = np.zeros((n_cycles, model_dim))
    elif spread_scope is None:
        prior_spread = None
    else:
        raise ValueError(f"unknown spread_scope {spread_scope!r}")

    prior_members = (
        np.zeros((n_cycles, member_count, model_dim)) if store_prior_members else None
    )
    analysis_mean = np.zeros((n_steps, model_dim))
    analysis_spread = np.zeros((n_steps, model_dim))
    sites_sorted = np.zeros((n_cycles, obs_dim), dtype=int)
    sites_order = np.zeros((n_cycles, obs_dim), dtype=int)
    metric_values = np.zeros((n_cycles, obs_dim))

    start = time.perf_counter()
    ensemble = ens0
    forecast = np.zeros_like(ensemble)
    for t in range(n_steps):
        forecast = advance_ensemble(ensemble, forecast, delta_t, cfg.forcing)

        if (
            prior_spread is not None
            and spread_scope == "every_step"
            and spread_stage == "pre_inflation"
        ):
            prior_spread[t] = np.std(forecast, axis=0)

        if t % every_n == 0:
            cycle = t // every_n
            if prior_members is not None:
                prior_members[cycle] = forecast
            if (
                prior_spread is not None
                and spread_scope == "assim_only"
                and spread_stage == "pre_inflation"
            ):
                prior_spread[cycle] = np.std(forecast, axis=0)

            forecast = eakf.inflate(forecast, inflation)

            if (
                prior_spread is not None
                and spread_scope == "assim_only"
                and spread_stage == "post_inflation"
            ):
                prior_spread[cycle] = np.std(forecast, axis=0)

            forecast, sites, metric_values[cycle] = greedy_targeted_cycle(
                forecast,
                data.obs[cycle],
                data.obs_error_var,
                loc_matrix,
                obs_dim,
                metric,
                h_matrix,
            )
            sites_order[cycle] = sites
            sites_sorted[cycle] = np.sort(sites)

        analysis_mean[t] = np.mean(forecast, axis=0)
        analysis_spread[t] = np.std(forecast, axis=0)
        ensemble = forecast
    elapsed = time.perf_counter() - start

    return TargetedRun(
        analysis_mean=analysis_mean,
        analysis_spread=analysis_spread,
        rmse=analysis_rmse(analysis_mean, data.truth),
        rmss=analysis_rmss(analysis_spread),
        ensemble=ensemble,
        sites_sorted=sites_sorted,
        sites_order=sites_order,
        metric_values=metric_values,
        prior_members=prior_members,
        prior_spread=prior_spread,
        elapsed_seconds=elapsed,
    )


# ---------------------------------------------------------------------------
# prescribed observation networks
# ---------------------------------------------------------------------------
@dataclass
class AssimilationRun:
    """Diagnostics of an assimilation run with a prescribed network."""

    analysis_mean: np.ndarray
    analysis_spread: np.ndarray
    rmse: np.ndarray
    rmss: np.ndarray
    ensemble: np.ndarray
    elapsed_seconds: float = 0.0

    def summary(self) -> str:
        """Mean RMSE and spread over the run, ignoring spin-up."""
        return (
            f"mean RMSE is {mean_after_spinup(self.rmse):.6f}\n"
            f"mean RMSS is {mean_after_spinup(self.rmss):.6f}"
        )


def run_preselected_sites_da(
    cfg: Config,
    data: L96Data,
    ens0: np.ndarray,
    sites_per_cycle: np.ndarray,
    *,
    n_steps: int | None = None,
    localization: float | None = None,
    inflation: float | None = None,
) -> AssimilationRun:
    """Assimilate sites chosen in advance, one row of ``sites_per_cycle`` per cycle.

    Used to follow up a targeted run: the same sites are assimilated again, but
    in ascending order instead of the order the metric produced.
    """
    n_steps = cfg.n_steps if n_steps is None else n_steps
    localization = cfg.localization if localization is None else localization
    inflation = cfg.inflation if inflation is None else inflation

    model_dim = data.model_dim
    every_n = data.assim_every_n_steps
    h_matrix = lorenz96.observation_matrix(model_dim)
    loc_matrix = loc.localization_matrix(model_dim, localization)

    analysis_mean = np.zeros((n_steps, model_dim))
    analysis_spread = np.zeros((n_steps, model_dim))

    start = time.perf_counter()
    ensemble = ens0
    forecast = np.zeros_like(ensemble)
    for t in range(n_steps):
        forecast = advance_ensemble(ensemble, forecast, data.delta_t, cfg.forcing)

        if t % every_n == 0:
            cycle = t // every_n
            forecast = eakf.inflate(forecast, inflation)
            forecast = assimilate_given_sites(
                forecast,
                data.obs[cycle],
                sites_per_cycle[cycle],
                data.obs_error_var,
                loc_matrix,
                h_matrix,
            )
        else:
            pass

        analysis_mean[t] = np.mean(forecast, axis=0)
        analysis_spread[t] = np.std(forecast, axis=0)
        ensemble = forecast
    elapsed = time.perf_counter() - start

    return AssimilationRun(
        analysis_mean=analysis_mean,
        analysis_spread=analysis_spread,
        rmse=analysis_rmse(analysis_mean, data.truth),
        rmss=analysis_rmss(analysis_spread),
        ensemble=ensemble,
        elapsed_seconds=elapsed,
    )


def run_fixed_site_da(
    cfg: Config,
    data: L96Data,
    ens0: np.ndarray,
    sites,
    *,
    inflation: float = FIXED_NETWORK_INFLATION,
    localization: float | None = None,
    n_steps: int | None = None,
) -> AssimilationRun:
    """Assimilate the same prescribed sites at every observation time."""
    n_steps = cfg.n_steps if n_steps is None else n_steps
    localization = cfg.localization if localization is None else localization
    return run_preselected_sites_da(
        cfg,
        data,
        ens0,
        np.tile(np.asarray(sites, dtype=int), (n_steps, 1)),
        n_steps=n_steps,
        localization=localization,
        inflation=inflation,
    )


def cached_targeted_run(
    cfg: Config,
    data: L96Data,
    ens0: np.ndarray,
    *,
    cache_name: str = "adaptive_assim.npz",
    **kwargs,
) -> TargetedRun:
    """Targeted run whose result is cached under ``output/<cache_name>``.

    The defaults reproduce the 1000-step targeted experiment of the paper
    (every-step prior spread, recorded before inflation, with the prior
    members kept).  Already-cached results are reused unless
    ``cfg.overwrite_cache`` is set, so the figures can be redrawn without
    repeating the assimilation.

    Parameters
    ----------
    cache_name
        File name inside ``cfg.output_dir``.
    **kwargs
        Forwarded to :func:`run_targeted_da`, allowing a different metric,
        spread record or observation count.
    """
    kwargs.setdefault("spread_scope", "every_step")
    kwargs.setdefault("spread_stage", "pre_inflation")
    kwargs.setdefault("store_prior_members", True)

    arrays = cached_npz(
        cfg.output_dir / cache_name,
        lambda: run_targeted_da(cfg, data, ens0, **kwargs).cache_arrays(),
        refresh=cfg.overwrite_cache,
    )
    return TargetedRun.from_cache(arrays)


# ---------------------------------------------------------------------------
# evaluation and timing
# ---------------------------------------------------------------------------
def evaluate_targeted_da(
    cfg: Config,
    data: L96Data,
    ensemble_size: int,
    localization: float,
    inflation: float,
    metric: Metric | None = None,
    *,
    n_steps: int | None = None,
) -> tuple[float, float]:
    """Mean RMSE and spread of a targeted run with the given ensemble size.

    Runs on its own initial ensemble, so this is the entry point for the
    sensitivity experiments that vary the ensemble size, the localization half
    width and the inflation while keeping everything else fixed.
    """
    ens0 = initial_ensemble(cfg, data, ensemble_size)
    run = run_targeted_da(
        cfg,
        data,
        ens0,
        n_steps=n_steps,
        localization=localization,
        inflation=inflation,
        metric=metric,
    )
    return mean_after_spinup(run.rmse), mean_after_spinup(run.rmss)


def no_assimilation_time(
    cfg: Config, data: L96Data, ens0: np.ndarray, *, n_steps: int | None = None
) -> float:
    """Wall-clock seconds of a forecast-only integration of the ensemble.

    This is the ``dctl`` reference of the timing figure: the cost of the same
    number of model steps with no analysis performed.
    """
    n_steps = cfg.n_steps if n_steps is None else n_steps
    start = time.perf_counter()
    ensemble = ens0
    forecast = np.zeros_like(ensemble)
    for _ in range(n_steps):
        forecast = advance_ensemble(ensemble, forecast, data.delta_t, cfg.forcing)
        ensemble = forecast
    return time.perf_counter() - start


def time_fixed_da(
    cfg: Config, data: L96Data, ens0: np.ndarray, n_obs: int, **kwargs
) -> float:
    """Seconds spent assimilating ``n_obs`` equidistant fixed sites."""
    start = time.perf_counter()
    run_fixed_site_da(cfg, data, ens0, np.arange(n_obs), **kwargs)
    return time.perf_counter() - start


def time_targeted_da(
    cfg: Config, data: L96Data, ens0: np.ndarray, n_obs: int, **kwargs
) -> float:
    """Seconds spent selecting and assimilating ``n_obs`` targeted sites."""
    start = time.perf_counter()
    run_targeted_da(cfg, data, ens0, obs_dim=n_obs, spread_scope=None, **kwargs)
    return time.perf_counter() - start
