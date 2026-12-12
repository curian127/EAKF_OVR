"""Configuration, directory layout and random seeds for the experiments.

Reference
---------
Shen (2026), "Targeted Observation Method using Ensemble Adjustment Kalman
Filter with Localization: Rigorous Derivation".

The defaults reproduce the experimental setup of the original single-file
script (``revision_script.py``): a 40-variable Lorenz-96 model integrated with
``delta_t = 0.05``, a 20-member ensemble, Gaspari-Cohn localization of half
width ``c = 8``, multiplicative prior inflation ``1.10`` and 10 observation
sites selected by the targeted-observation metric.

All paths are derived from :attr:`Config.case_dir`, which defaults to the
repository root so that ``DATA/``, ``INITENS/``, ``output/`` and ``figure/``
are found regardless of the directory the caller runs from.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Repository root.  Used as the default case directory.
REPO_ROOT = Path(__file__).resolve().parents[1]

#: Seed for Python's built-in ``random`` module, kept from the original script.
#: Every random draw in this code base goes through ``numpy.random`` instead,
#: so this seed alone does not make a run reproducible - see ``numpy_seed``.
PYTHON_RANDOM_SEED = 354

#: Number of observation times discarded as spin-up in the reported means.
SPINUP_DISCARD_STEPS = 200

#: Number of random observation networks drawn in the network-comparison studies.
N_RANDOM_NETWORKS = 45

#: Number of shifted equidistant networks in the pilot study of figure 1; the
#: fixed-network study of figure 4 uses one shift per site of the grid instead,
#: which is the same number for the default 40-grid, 10-site setup.
N_EQUIDISTANT_OFFSETS = 4

#: Wall-clock seconds of the no-assimilation control integration, measured once
#: by hand in the original script (its ``dctl``) and used by the timing figure
#: as the denominator of the time-increase ratio.  :func:`eakf_tom.experiments.
#: no_assimilation_time` measures the same quantity again on the current machine.
NO_DA_TIME_REFERENCE = 1.684


@dataclass
class Config:
    """Model, assimilation and I/O settings for one experiment session."""

    # -- Lorenz-96 model ---------------------------------------------------
    model_dim: int = 40
    delta_t: float = 0.05
    forcing: float = 8.0

    # -- Truth and observation generation ----------------------------------
    spinup_steps: int = 14400
    truth_steps: int = 10000
    assim_every_n_steps: int = 4

    # -- Ensemble data assimilation ----------------------------------------
    ensemble_size: int = 20
    localization: float = 8.0
    inflation: float = 1.10
    obs_dim: int = 10

    # -- Experiment length used by the figures -----------------------------
    n_steps: int = 1000

    # -- Reproducibility ---------------------------------------------------
    #: ``None`` reproduces the original script, which left numpy's legacy
    #: global generator unseeded (only the cached ``.npz`` files made runs
    #: repeatable).  Set an integer to run on a freshly seeded generator.
    numpy_seed: int | None = None
    python_random_seed: int = PYTHON_RANDOM_SEED

    # -- Directories -------------------------------------------------------
    case_dir: Path = REPO_ROOT
    #: Recompute the experiment results in ``output/`` (``--refresh``).
    overwrite_cache: bool = False
    #: Regenerate ``DATA/`` and ``INITENS/`` (``--refresh-data``).  Off by
    #: default: those files are the frozen inputs that reproduce the figures,
    #: and they are only rebuilt when missing.
    refresh_data: bool = False

    def __post_init__(self) -> None:
        self.case_dir = Path(self.case_dir)
        self.apply_seeds()

    # -- random numbers ----------------------------------------------------
    def apply_seeds(self) -> None:
        """Seed Python's ``random`` module and build :attr:`rng`."""
        random.seed(self.python_random_seed)
        if self.numpy_seed is None:
            self.rng = np.random  # legacy global generator, as in the original
        else:
            self.rng = np.random.default_rng(self.numpy_seed)

    # -- paths -------------------------------------------------------------
    @property
    def data_dir(self) -> Path:
        """Cached model/observation data (truth, spin-up, observations)."""
        return self.case_dir / "DATA"

    @property
    def init_ens_dir(self) -> Path:
        """Cached initial ensembles, one file per ensemble size."""
        return self.case_dir / "INITENS"

    @property
    def output_dir(self) -> Path:
        """Cached experiment results."""
        return self.case_dir / "output"

    @property
    def figure_dir(self) -> Path:
        """Destination of the figures saved with ``--save``."""
        return self.case_dir / "figure"

    def prepare_directories(self) -> None:
        """Create the four experiment directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.init_ens_dir,
            self.output_dir,
            self.figure_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    # -- reporting ---------------------------------------------------------
    def describe(self) -> str:
        """One-line description of the assimilation settings."""
        return (
            f"EAKF with {self.ensemble_size} members, "
            f"localization c = {self.localization}, "
            f"inflation = {self.inflation}, "
            f"{self.obs_dim} observation sites"
        )


def config_from_args(args) -> Config:
    """Build a :class:`Config` from parsed command-line arguments.

    Only options the caller actually supplied are applied, so a script can
    expose a subset of the settings without clobbering the defaults.
    """
    overrides = {}
    for name in (
        "model_dim",
        "delta_t",
        "forcing",
        "spinup_steps",
        "truth_steps",
        "assim_every_n_steps",
        "ensemble_size",
        "localization",
        "inflation",
        "obs_dim",
        "n_steps",
        "refresh_data",
        "numpy_seed",
        "case_dir",
    ):
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = value
    if getattr(args, "refresh_cache", False):
        overrides["overwrite_cache"] = True
    if getattr(args, "refresh_data", False):
        overrides["refresh_data"] = True
    return Config(**overrides)
