"""Metrics for targeted observation selection, and site-selection helpers.

The paper ranks candidate observation sites by the reduction in ensemble
variance that assimilating them would produce.  Three variants appear in the
original script:

``OVR``
    The localized quantity (``comp_OVR``), the one used for the paper's
    targeted-observation experiments.
``OVR without localization``
    The same expression evaluated with the raw ensemble correlations
    (``comp_OVR_nolocal``), used to show that localization is essential.
``ORVR``
    A relative form that drops the local prior variance factor
    (``comp_ORVR``).
"""

from __future__ import annotations

import numpy as np

#: Prior variances at or below this value are treated as degenerate, as in the
#: original script (note this floor differs from the one in :mod:`eakf_tom.eakf`).
POSTERIOR_VARIANCE_FLOOR = 0.01


def posterior_variance(
    prior_var: np.ndarray,
    obs_error_var: np.ndarray,
    floor: float = POSTERIOR_VARIANCE_FLOOR,
) -> np.ndarray:
    """Bayesian posterior variance after assimilating one observation per site.

    Grid points whose prior variance is at or below ``floor`` keep their prior
    value, which is the guard the original script used to avoid dividing by a
    variance that has collapsed.
    """
    prior_var = np.asarray(prior_var, dtype=float)
    obs_error_var = np.asarray(obs_error_var, dtype=float)
    post_var = prior_var.copy()
    active = prior_var > floor
    post_var[active] = 1.0 / (1.0 / prior_var[active] + 1.0 / obs_error_var[active])
    return post_var


def observation_variance_reduction(
    ensemble: np.ndarray,
    obs_error_var: np.ndarray,
    localization: np.ndarray,
) -> np.ndarray:
    """OVR of every potential observation site: the localized variance reduction.

    For each candidate site ``j`` the metric sums, over the grid points the
    localization admits, the variance that assimilating site ``j`` would
    remove.  It combines the ensemble correlation, the local prior variance and
    the localization factor, and is evaluated on the prior ensemble before any
    analysis is performed.

    Parameters
    ----------
    ensemble
        Prior ensemble, ``(N, model_dim)``.
    obs_error_var
        Observation error variance at each grid, ``(model_dim,)``, assuming a
        potential observation site at every model grid.
    localization
        ``(model_dim, model_dim)`` localization matrix.

    Returns
    -------
    Array of length ``model_dim`` whose entry ``j`` is the OVR of site ``j``.
    """
    model_dim = ensemble.shape[1]
    corr_mat = np.corrcoef(ensemble.T)
    prior_var = np.var(ensemble, axis=0)
    post_var = posterior_variance(prior_var, obs_error_var)
    prior_std = np.sqrt(prior_var)
    post_std = np.sqrt(post_var)

    ovr = np.zeros(model_dim)
    for j in range(model_dim):
        rho = localization[j]
        admitted = np.where(rho > 0)[0]
        contribution = (
            corr_mat[j][admitted] ** 2
            * prior_var[admitted]
            * (1.0 - (rho[admitted] * (post_std[admitted] / prior_std[admitted] - 1.0) + 1.0) ** 2)
        )
        ovr[j] = np.sum(contribution)
    return ovr


def observation_variance_reduction_nolocal(
    ensemble: np.ndarray,
    obs_error_var: np.ndarray,
) -> np.ndarray:
    """OVR as in :func:`observation_variance_reduction`, but without localization.

    Every grid point is admitted into the sum, which is the "ignoring
    localization" configuration of the paper.
    """
    model_dim = ensemble.shape[1]
    corr_mat = np.corrcoef(ensemble.T)
    prior_var = np.var(ensemble, axis=0)
    post_var = posterior_variance(prior_var, obs_error_var)
    prior_std = np.sqrt(prior_var)
    post_std = np.sqrt(post_var)

    ovr = np.zeros(model_dim)
    for j in range(model_dim):
        contribution = (
            corr_mat[j] ** 2
            * prior_var
            * (1.0 - (post_std / prior_std) ** 2)
        )
        ovr[j] = np.sum(contribution)
    return ovr


def relative_variance_reduction(
    ensemble: np.ndarray,
    obs_error_var: np.ndarray,
    localization: np.ndarray,
) -> np.ndarray:
    """ORVR: the localized variance reduction relative to the local prior variance.

    Identical to :func:`observation_variance_reduction` except that the local
    prior variance factor is dropped from each contribution, so the metric
    reports the fractional reduction rather than an absolute variance.
    """
    model_dim = ensemble.shape[1]
    corr_mat = np.corrcoef(ensemble.T)
    prior_var = np.var(ensemble, axis=0)
    post_var = posterior_variance(prior_var, obs_error_var)
    prior_std = np.sqrt(prior_var)
    post_std = np.sqrt(post_var)

    orvr = np.zeros(model_dim)
    for j in range(model_dim):
        rho = localization[j]
        admitted = np.where(rho > 0)[0]
        contribution = corr_mat[j][admitted] ** 2 * (
            1.0 - (rho[admitted] * (post_std[admitted] / prior_std[admitted] - 1.0) + 1.0) ** 2
        )
        orvr[j] = np.sum(contribution)
    return orvr


def max_ovr_site(metric_values: np.ndarray, excluded_sites) -> tuple[float, int]:
    """Return the largest metric value among sites not already selected.

    Parameters
    ----------
    metric_values
        Metric of every candidate site, ``(model_dim,)``.  The array is copied,
        so the caller's array is not modified.
    excluded_sites
        Sites that have already been assimilated in this cycle; their values
        are masked out.  May be an empty list.

    Returns
    -------
    ``(value, site)``.  Ties are resolved towards the smallest site index, as
    in the original script.
    """
    values = np.array(metric_values, dtype=float)
    if len(excluded_sites) > 0:
        values[np.asarray(excluded_sites, dtype=int)] = np.nan
    best = np.nanmax(values)
    matching = np.where(values == best)[0]
    return float(best), int(matching[0])


def selection_counts(selected_sites: np.ndarray, model_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """How often each grid was selected as an observation site.

    Parameters
    ----------
    selected_sites
        ``(n_cycles, n_sites)`` indices of the selected sites.
    model_dim
        Number of model grid points.

    Returns
    -------
    ``(selected_flags, counts)`` where ``selected_flags[i, j]`` says whether
    grid ``j`` was used in cycle ``i`` and ``counts[j]`` is the total number of
    cycles that used grid ``j``.
    """
    selected_sites = np.asarray(selected_sites, dtype=int)
    selected_flags = np.zeros((selected_sites.shape[0], model_dim), dtype=bool)
    for cycle, sites in enumerate(selected_sites):
        selected_flags[cycle, sites] = True
    return selected_flags, selected_flags.sum(axis=0)
