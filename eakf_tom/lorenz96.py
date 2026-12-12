"""The Lorenz-96 model, its time stepping and the observation operator.

The model follows the setup of the paper: ``model_dim = 40`` grid points,
forcing ``F = 8`` and a fourth-order Runge-Kutta step of size ``delta_t = 0.05``
(the original script called the stepper ``RK45``, but it is the classical
four-stage RK4 scheme, not an adaptive Runge-Kutta-Fehlberg solver).
"""

from __future__ import annotations

from functools import partial
from typing import Callable

import numpy as np

#: Standard Lorenz-96 forcing.
FORCING_DEFAULT = 8.0


def rk4_step(x: np.ndarray, rhs: Callable[[np.ndarray], np.ndarray], h: float) -> np.ndarray:
    """Advance ``x`` by one classical four-stage Runge-Kutta step of size ``h``."""
    k1 = rhs(x)
    k2 = rhs(x + h / 2 * k1)
    k3 = rhs(x + h / 2 * k2)
    k4 = rhs(x + h * k3)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def l96_rhs(x: np.ndarray, forcing: float = FORCING_DEFAULT) -> np.ndarray:
    """Right-hand side of the Lorenz-96 equations on a cyclic domain."""
    return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + forcing


def l96_step(
    x: np.ndarray,
    delta_t: float,
    forcing: float = FORCING_DEFAULT,
) -> np.ndarray:
    """Advance a single Lorenz-96 state (one grid vector or one member) by ``delta_t``."""
    return rk4_step(x, partial(l96_rhs, forcing=forcing), delta_t)


def spinup(
    model_dim: int,
    delta_t: float,
    n_steps: int,
    *,
    forcing: float = FORCING_DEFAULT,
    rng=np.random,
) -> np.ndarray:
    """Integrate from a random state to obtain a point on the model attractor."""
    x = rng.normal(size=model_dim)
    for _ in range(n_steps):
        x = l96_step(x, delta_t, forcing)
    return x


def integrate_trajectory(
    x0: np.ndarray,
    n_states: int,
    delta_t: float,
    *,
    forcing: float = FORCING_DEFAULT,
) -> np.ndarray:
    """Return ``n_states`` consecutive model states starting at ``x0``.

    The first row is ``x0`` itself, so ``n_states - 1`` time steps are taken.
    """
    trajectory = np.zeros((n_states, x0.size))
    trajectory[0] = x0
    for t in range(n_states - 1):
        trajectory[t + 1] = l96_step(trajectory[t], delta_t, forcing)
    return trajectory


def observation_matrix(model_dim: int) -> np.ndarray:
    """Identity observation operator: a potential observation site at every grid."""
    return np.eye(model_dim)


def H_op(x: np.ndarray, H_mat: np.ndarray) -> np.ndarray:
    """Apply the observation operator.

    ``x`` is a state vector ``(model_dim,)`` or an ensemble ``(N, model_dim)``,
    laid out with the member index first.  With the identity operator the
    result keeps that layout: ``(model_dim,)`` for a state and
    ``(model_dim, N)`` for an ensemble.
    """
    return np.dot(H_mat, np.transpose(x))


def simulate_observations(
    truth: np.ndarray,
    every_n_steps: int,
    obs_error_var: np.ndarray,
    H_mat: np.ndarray,
    *,
    rng=np.random,
) -> np.ndarray:
    """Sample the truth every ``every_n_steps`` steps and add Gaussian noise."""
    sampled = truth[::every_n_steps]
    obs = np.array([H_op(state, H_mat) for state in sampled])
    return obs + np.sqrt(obs_error_var) * rng.normal(size=obs.shape)
