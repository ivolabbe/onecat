"""The max-matched calls of the detection-study scripts, computed by onecat.

The scripts were written against aperpy's max-matched branch (max_matched.py); this module keeps those call names and
signatures and builds every image with onecat (onecat.smoothed_max, matched_stack, aperpy_factors, gaussianize), so
onecat makes all detection maps of the study. aperpy is no longer imported; tests/test_study_smoke.py compares the two
on a mock where aperpy's branch is available.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from onecat.bands import BAND_EDGES  # noqa: F401  (re-exported for the scripts)
from onecat.detimage import smoothed_max as _smoothed_max
from onecat.noise import NoiseFactors, aperpy_factors
from onecat.noise import rescaled_rms as _rescaled_rms
from onecat.select import template_selection  # noqa: F401
from onecat.significance import effective_templates, flag_threshold, gaussianize, robust_sigma, smooth
from onecat.stack import matched_stack
from onecat.templates import SHAPE_TEMPLATES, default_bank  # noqa: F401


def template_bank(bands: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """onecat's default bank (line templates for NIRCam bands, flat, the SED shapes): names and (K, N) weights."""
    bank = default_bank(list(bands))
    return [t.name for t in bank], np.array([t.weights for t in bank], float)


def noise_region_factors(sci: np.ndarray, wht: np.ndarray, nreg: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """(weight-region thresholds, rms factors) of one band: onecat.noise.aperpy_factors, aperpy's own fit (mean free
    above the lowest-weight class; the v01-v23 runs fixed it at zero in every class, about 2% lower there)."""
    nf = aperpy_factors(sci, wht, nreg)
    return nf.thresholds, nf.factors


def rescaled_rms(wht: np.ndarray, thresholds: np.ndarray, factors: np.ndarray) -> np.ndarray:
    return _rescaled_rms(wht, NoiseFactors(np.asarray(thresholds, float), np.asarray(factors, float)))


def smoothed_template(scis, rmss, row, kernel, sigma: float = 1.0) -> np.ndarray:
    """S = (kernel * D) / sigma of one template (a linear stack: NIRCam opt, oracle); -inf without data."""
    return (smooth(matched_stack(scis, rmss, np.asarray(row, float)), np.asarray(kernel, np.float32)) / sigma).astype(np.float32)


def template_noise(scis, rmss, weights, kernel, step: int = 3) -> np.ndarray:
    """sigma_k: 3-sigma-clipped standard deviation of each smoothed template image, every step-th pixel (aperpy's
    definition, kept to reproduce v11-v15; onecat itself now takes sigma_k = ||K||_2 from the weight maps)."""
    return np.array([robust_sigma(smoothed_template(scis, rmss, w, kernel)[::step, ::step]) for w in np.atleast_2d(weights)])


def thresholds(thresh: float, sigmas, k_eff: float, sigma_ref: float | None = None) -> tuple[float, float]:
    """(threshold on G, single-template threshold on S_k): SEP's thresh on an image smoothed to noise sigma_ref."""
    t = float(thresh / (np.median(sigmas) if sigma_ref is None else sigma_ref))
    return t, flag_threshold(t, k_eff)


def max_matched_arrays(scis, rmss, weights, kernel, thresh: float = 1.2, k_eff: float | None = None, sigmas=None,
                       sigma_ref: float | None = None):
    """(G, kmax, meta) of in-memory bands: onecat.smoothed_max, then Gaussianized with K_eff (measured on the negated
    images if not given); meta: k_eff, sigmas, thresh_detect, thresh_flag, bits."""
    kernel = np.asarray(kernel, np.float32)
    weights = np.atleast_2d(np.asarray(weights, float))
    if sigmas is None:
        sigmas = template_noise(scis, rmss, weights, kernel)
    if k_eff is None:
        neg, _, _ = _smoothed_max([-s for s in scis], rmss, weights, kernel, sigmas)
        k_eff = effective_templates(neg)
    t_det, t_flag = thresholds(thresh, sigmas, k_eff, sigma_ref)
    smax, kmax, bits = _smoothed_max(scis, rmss, weights, kernel, sigmas, t_flag)
    return gaussianize(smax, k_eff), kmax, dict(k_eff=k_eff, sigmas=sigmas, thresh_detect=t_det, thresh_flag=t_flag, bits=bits)
