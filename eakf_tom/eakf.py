"""Ensemble Adjustment Kalman Filter updates.

Each observation is assimilated one at a time, the standard sequential form of
ensemble Kalman filtering: the prior ensemble is adjusted to the scalar
posterior mean and variance, the resulting increments are regressed onto every
model grid point, and the regression is scaled by the localization factor.

Note that the analysis routines update the ensemble **in place** and return the
same array object.  This matches the original script and lets a caller reuse a
single ensemble buffer across analysis cycles; pass ``ensemble.copy()`` if the
prior ensemble is needed afterwards.
"""

from __future__ import annotations

import numpy as np

from .lorenz96 import H_op

#: Prior variances at or below this value are treated as degenerate: the
#: observation is then ignored and the posterior equals the prior.
PRIOR_VARIANCE_FLOOR = 0.001


def inflate(ensemble: np.ndarray, inflation: float) -> np.ndarray:
    """Multiplicatively inflate the ensemble about its mean, in place.

    ``ensemble[n] <- inflation * (ensemble[n] - mean) + mean`` for every member.
    """
    mean = np.mean(ensemble, axis=0)
    ensemble[:] = inflation * (ensemble - mean) + mean
    return ensemble


def obs_increment(
    ensemble: np.ndarray,
    observation: float,
    obs_error_var: float,
) -> np.ndarray:
    """Increments that adjust ``ensemble`` to the Bayesian posterior of one observation.

    Uses the ensemble (biased) variance and the Kalman update for a scalar
    observation with error variance ``obs_error_var``.
    """
    prior_mean = np.mean(ensemble)
    prior_var = np.var(ensemble)
    if prior_var > PRIOR_VARIANCE_FLOOR:
        post_var = 1.0 / (1.0 / prior_var + 1.0 / obs_error_var)
        post_mean = post_var * (prior_mean / prior_var + observation / obs_error_var)
    else:
        post_var = prior_var
        post_mean = prior_mean

    updated = ensemble - prior_mean + post_mean
    variance_ratio = post_var / prior_var
    updated = np.sqrt(variance_ratio) * (updated - post_mean) + post_mean
    return updated - ensemble


def eakf_analysis_1obs(
    ensemble: np.ndarray,
    observation: float,
    obs_error_var: float,
    H_mat: np.ndarray,
    localization: np.ndarray,
) -> np.ndarray:
    """Assimilate a single scalar observation into ``ensemble``, in place.

    Parameters
    ----------
    ensemble
        Prior ensemble, ``(N, model_dim)``, updated in place.
    observation
        Observed value at the site of interest.
    obs_error_var
        Error variance of that observation.
    H_mat
        Observation operator projecting the state onto that one scalar (a
        single row of the identity operator for a direct grid measurement).
    localization
        Localization factors for this site, one per model grid,
        ``(model_dim,)`` - typically a column of the localization matrix.

    Returns
    -------
    The updated ``ensemble`` (the same object that was passed in).

    Notes
    -----
    The regression coefficient ``cov(x_j, y) / var(y)`` is applied only where
    it and the localization factor share a sign, so a localization factor of
    zero leaves that grid point untouched.
    """
    model_dim = ensemble.shape[1]
    obs_proj = np.asarray(H_op(ensemble, H_mat)).reshape(-1)
    increments = np.asarray(
        obs_increment(obs_proj, observation, obs_error_var)
    ).reshape(-1)

    for j in range(model_dim):
        covar = np.cov(ensemble[:, j], obs_proj)
        regression = covar[0, 1] / covar[1, 1]
        factor = localization[j]
        if regression * factor > 0:
            ensemble[:, j] = ensemble[:, j] + regression * factor * increments
    return ensemble


def eakf_analysis_sequential(
    ensemble: np.ndarray,
    observations: np.ndarray,
    obs_error_var: np.ndarray,
    H_mat: np.ndarray,
    localization: np.ndarray,
) -> np.ndarray:
    """Assimilate several observations one after another, in place.

    ``observations`` and ``obs_error_var`` hold one value per observation
    site; ``H_mat`` maps the state onto all of them at once and
    ``localization`` is the full ``(model_dim, n_obs)`` matrix.  Each site sees
    an ensemble that already absorbed the previous sites, so the result equals
    repeated calls to :func:`eakf_analysis_1obs` and depends on the order of
    the sites.  The individual-site form is what the paper's experiments use.
    """
    model_dim = ensemble.shape[1]
    for i in range(len(observations)):
        projected = H_op(ensemble, H_mat)[i]
        increments = np.asarray(
            obs_increment(projected, observations[i], obs_error_var[i])
        ).reshape(-1)
        for j in range(model_dim):
            covar = np.cov(ensemble[:, j], projected)
            regression = covar[0, 1] / covar[1, 1]
            factor = localization[j, i]
            if regression * factor > 0:
                ensemble[:, j] = ensemble[:, j] + regression * factor * increments
    return ensemble
