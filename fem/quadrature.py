"""Shared triangle integration for axisymmetric AC conductors and core losses."""
from __future__ import annotations

import numpy as np

# Positive degree-four Dunavant rule, normalized to an area average.
_BARYCENTRIC = np.array([
    np.roll([a, a, 1.0 - 2.0 * a], i)
    for a in (0.4459484909159649, 0.09157621350977074)
    for i in range(3)
])
WEIGHTS = np.repeat([0.22338158967801147, 0.10995174365532187], 3)


def sample(nodal_values: np.ndarray) -> np.ndarray:
    """Interpolate P1 values from (..., 3) triangle vertices to (..., 6) points."""
    return nodal_values @ _BARYCENTRIC.T


def mean_inverse_radius(radii: np.ndarray) -> np.ndarray:
    """Area-average 1/r over each meridian triangle of a ring conductor."""
    return (1.0 / np.maximum(sample(radii), 1e-12)) @ WEIGHTS
