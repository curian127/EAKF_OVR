"""Gaspari-Cohn localization.

The target of the paper's derivation is a localization matrix built from the
compactly supported fifth-order correlation function of Gaspari & Cohn (1999).
The original script named this function ``comp_cov_factor``.
"""

from __future__ import annotations

import numpy as np


def gaspari_cohn(z: float, c: float) -> float:
    """Gaspari-Cohn correlation factor for distance ``z`` and half width ``c``.

    The factor is 1 at zero distance, decays smoothly to 0 at ``2c`` and is
    exactly 0 beyond that, which gives the localization matrix compact support.
    """
    z = abs(z)
    if z <= c:
        r = z / c
        return (((-0.25 * r + 0.5) * r + 0.625) * r - 5.0 / 3.0) * r**2 + 1.0
    if z >= c * 2.0:
        return 0.0
    r = z / c
    return (
        ((((r / 12.0 - 0.5) * r + 0.625) * r + 5.0 / 3.0) * r - 5.0) * r
        + 4.0
        - 2.0 / (3.0 * r)
    )


def localization_matrix(model_dim: int, c: float) -> np.ndarray:
    """Full ``(model_dim, model_dim)`` localization matrix with half width ``c``.

    Distances are measured along the cyclic grid, so a pair never looks
    further apart than half a domain.
    """
    matrix = np.zeros((model_dim, model_dim))
    for i in range(model_dim):
        for j in range(model_dim):
            distance = abs(i - j)
            if distance > model_dim / 2.0:
                distance = model_dim - distance
            matrix[i, j] = gaspari_cohn(distance, c)
    return matrix
