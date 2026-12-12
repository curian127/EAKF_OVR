"""The Lorenz-96 truth and observation dataset shared by all experiments.

Three caches are built on demand under ``DATA/``, matching the original
script's file names so existing data keeps working:

``L96spinup_data.npz``
    the attractor state the truth starts from (keys ``x0``, ``dt``, ``L``)
``L96true_data.npz``
    the truth trajectory (key ``Xtrue``)
``L96_obs.npz``
    the noisy observations of the truth (keys ``OBS``, ``var``)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import lorenz96
from .config import Config
from .io_utils import load_npz, save_npz


@dataclass
class L96Data:
    """Model constants plus the truth and observation records."""

    #: Attractor state the truth integration starts from.
    x0: np.ndarray
    delta_t: float
    model_dim: int
    forcing: float
    #: Truth trajectory, ``(truth_steps, model_dim)``.
    truth: np.ndarray
    #: Observations of the truth, ``(truth_steps // assim_every_n_steps, model_dim)``,
    #: one row per observation time and one column per model grid (the
    #: identity observation operator means every grid is a potential site).
    obs: np.ndarray
    #: Observation error variance at each grid, ``(model_dim,)``.
    obs_error_var: np.ndarray
    assim_every_n_steps: int

    @property
    def n_obs_times(self) -> int:
        """Number of observation times in the record."""
        return self.obs.shape[0]

    def truth_at(self, step: int) -> np.ndarray:
        """Truth state at model step ``step``."""
        return self.truth[step]


def build_l96_data(cfg: Config) -> L96Data:
    """Load the Lorenz-96 dataset, generating and caching what is missing."""
    cfg.prepare_directories()
    x0, delta_t, model_dim = _load_or_create_spinup(cfg)
    truth = _load_or_create_truth(cfg, x0, delta_t, model_dim)
    obs, obs_error_var = _load_or_create_observations(cfg, truth, model_dim)
    return L96Data(
        x0=x0,
        delta_t=delta_t,
        model_dim=model_dim,
        forcing=cfg.forcing,
        truth=truth,
        obs=obs,
        obs_error_var=obs_error_var,
        assim_every_n_steps=cfg.assim_every_n_steps,
    )


def _load_or_create_spinup(cfg: Config) -> tuple[np.ndarray, float, int]:
    """Spin the Lorenz-96 model up onto its attractor, or read the cached state."""
    path: Path = cfg.data_dir / "L96spinup_data.npz"
    if path.exists() and not cfg.refresh_data:
        stored = load_npz(path)
        print(f"[data] loaded spin-up state from {path}")
        # As in the original script, the stored step size and dimension win over
        # the configuration, so a cached dataset is always reproduced as it was.
        delta_t = float(stored["dt"])
        model_dim = int(stored["L"])
        if (model_dim, delta_t) != (cfg.model_dim, cfg.delta_t):
            print(
                f"[data] note: cached spin-up uses model_dim={model_dim}, "
                f"delta_t={delta_t}, not the configured "
                f"({cfg.model_dim}, {cfg.delta_t})"
            )
        return stored["x0"], delta_t, model_dim

    model_dim, delta_t = cfg.model_dim, cfg.delta_t
    x0 = lorenz96.spinup(
        model_dim,
        delta_t,
        cfg.spinup_steps,
        forcing=cfg.forcing,
        rng=cfg.rng,
    )
    save_npz(path, {"x0": x0, "dt": delta_t, "L": model_dim})
    print(f"[data] completed {cfg.spinup_steps}-step spin-up and saved {path}")
    return x0, delta_t, model_dim


def _load_or_create_truth(
    cfg: Config,
    x0: np.ndarray,
    delta_t: float,
    model_dim: int,
) -> np.ndarray:
    """Integrate the truth trajectory, or read the cached one."""
    path: Path = cfg.data_dir / "L96true_data.npz"
    if path.exists() and not cfg.refresh_data:
        stored = load_npz(path)
        print(f"[data] loaded truth trajectory from {path}")
        return stored["Xtrue"]

    truth = lorenz96.integrate_trajectory(
        x0, cfg.truth_steps, delta_t, forcing=cfg.forcing
    )
    save_npz(path, {"Xtrue": truth})
    print(f"[data] generated {cfg.truth_steps}-step truth trajectory in {path}")
    return truth


def _load_or_create_observations(
    cfg: Config,
    truth: np.ndarray,
    model_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample and perturb the truth, or read the cached observations."""
    path: Path = cfg.data_dir / "L96_obs.npz"
    if path.exists() and not cfg.refresh_data:
        stored = load_npz(path)
        print(f"[data] loaded observations from {path}")
        return stored["OBS"], stored["var"]

    # Unit observation error variance at every grid; the original script used a
    # spatially varying variance here but instantiated it as ones.
    obs_error_var = np.ones(model_dim)
    obs = lorenz96.simulate_observations(
        truth,
        cfg.assim_every_n_steps,
        obs_error_var,
        lorenz96.observation_matrix(model_dim),
        rng=cfg.rng,
    )
    save_npz(path, {"OBS": obs, "var": obs_error_var})
    print(f"[data] simulated observations at every {cfg.assim_every_n_steps} steps in {path}")
    return obs, obs_error_var
