"""Linear stacks of the bands for one SED template (all bands share one PSF).

For template weights t_b (relative flux per band) and per-pixel rms_b:

    D = sum_b t_b sci_b / rms_b^2 / sqrt(sum_b t_b^2 / rms_b^2)     S/N image of a source with that SED
    F = sum_b t_b sci_b / rms_b^2 / (sum_b t_b^2 / rms_b^2)          flux stack (its total-magnitude image), in the flux
                                                                     units of a band with t_b = 1
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def weighted_sums(scis: Sequence[np.ndarray], rmss: Sequence[np.ndarray], weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(sum_b t_b sci_b / rms_b^2, sum_b t_b^2 / rms_b^2) in float64, skipping bands with t_b = 0; rms inf: no data."""
    num = np.zeros(np.shape(scis[0]), np.float64)
    den = np.zeros(np.shape(scis[0]), np.float64)
    for t, s, r in zip(weights, scis, rmss):
        if t == 0:
            continue
        ivar = np.where(np.isfinite(r), 1.0 / np.where(np.isfinite(r), r, 1.0) ** 2, 0.0)
        num += t * s * ivar
        den += t * t * ivar
    return num, den


def matched_stack(scis: Sequence[np.ndarray], rmss: Sequence[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """D, the S/N image of a source with the template's SED (float32); -inf where no band of the template has data."""
    num, den = weighted_sums(scis, rmss, np.asarray(weights, float))
    good = den > 0
    return np.where(good, num / np.sqrt(np.where(good, den, 1.0)), -np.inf).astype(np.float32)


def flux_stack(scis: Sequence[np.ndarray], rmss: Sequence[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """F, the inverse-variance flux stack for the template's SED (float32); NaN where no band of the template has data."""
    num, den = weighted_sums(scis, rmss, np.asarray(weights, float))
    good = den > 0
    return np.where(good, num / np.where(good, den, 1.0), np.nan).astype(np.float32)
