"""Smoothing, noise and significance of template images.

Each matched stack D_k is smoothed with one Gaussian kernel and divided by its measured smoothed noise sigma_k:
S_k = (kernel * D_k) / sigma_k. The maximum over K templates, S_max, is mapped to a unit-normal significance

    G = Phi^-1(Phi(S_max)^K_eff),

where K_eff, the effective number of independent templates, is measured from the maximum of the negated S_k (noise,
plus sources turned negative, whose upper tail is noise): K_eff = ln(1/2) / ln Phi(median). A catalog threshold t on G
corresponds to the single-template threshold t_flag = Phi^-1(Phi(t)^(1/K_eff)) on each S_k.
"""
from __future__ import annotations

import numpy as np
from astropy.convolution import Gaussian2DKernel
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import convolve
from scipy.special import log_ndtr, ndtri


def gaussian_kernel(fwhm: float = 3.5, size: int | None = None) -> np.ndarray:
    """Unit-sum Gaussian kernel of the given FWHM (px), as the MINERVA release builds it (sigma = FWHM / 2.35)."""
    kw = {} if size is None else {"x_size": size, "y_size": size}
    return np.asarray(Gaussian2DKernel(x_stddev=fwhm / 2.35, factor=1, **kw), np.float32)


def smooth(d: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """kernel * d with zero outside the data; -inf where d has no data (d = -inf). float32."""
    valid = np.isfinite(d)
    sm = convolve(np.where(valid, d, 0.0).astype(np.float32), kernel, mode="constant", cval=0.0)
    return np.where(valid, sm, -np.inf).astype(np.float32)


def robust_sigma(values: np.ndarray) -> float:
    """Sigma-clipped (3 sigma) standard deviation of the finite values."""
    v = values[np.isfinite(values)]
    if v.size < 100:
        raise ValueError(f"only {v.size} finite values: too few to measure a noise")
    return float(sigma_clipped_stats(v, sigma=3.0)[2])


def effective_templates(negated_max: np.ndarray) -> float:
    """K_eff from the maximum of the negated S_k: the number of independent unit normals with the same median maximum."""
    med = float(np.median(negated_max[np.isfinite(negated_max)]))
    return max(1.0, float(np.log(0.5) / log_ndtr(med)))


def gaussianize(smax: np.ndarray, k_eff: float) -> np.ndarray:
    """G = Phi^-1(Phi(S_max)^K_eff), float32; 0 where S_max has no data.

    Computed in float64; where the upper tail underflows (S_max above ~38) the asymptotic form
    sqrt(S_max^2 - 2 ln K_eff) is used, so G stays finite and monotonic.
    """
    d = np.where(np.isfinite(smax), np.asarray(smax, np.float64), 0.0)
    logcdf = k_eff * log_ndtr(d)
    low = logcdf < np.log(0.5)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        g = np.where(low, ndtri(np.exp(np.minimum(logcdf, 0.0))), -ndtri(-np.expm1(logcdf)))
        tail = np.sqrt(np.maximum(d ** 2 - 2.0 * np.log(k_eff), 0.0))
    g = np.where(np.isfinite(g), g, tail)
    return np.where(np.isfinite(smax), g, 0.0).astype(np.float32)


def snr_from_significance(g: np.ndarray | float, k_eff: float) -> np.ndarray:
    """The inverse of gaussianize: S_max = Phi^-1(Phi(G)^(1/K_eff)), the matched-filter S/N of the best template.

    Computed in float64; in the far tail the asymptotic form sqrt(G^2 + 2 ln K_eff) is used.
    """
    x = np.asarray(g, np.float64)
    logcdf = log_ndtr(x) / k_eff
    low = logcdf < np.log(0.5)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        s = np.where(low, ndtri(np.exp(np.minimum(logcdf, 0.0))), -ndtri(-np.expm1(logcdf)))
        tail = np.sqrt(x ** 2 + 2.0 * np.log(k_eff))
    return np.where(np.isfinite(s), s, tail)


def flag_threshold(thresh_sigma: float, k_eff: float) -> float:
    """The single-template threshold on S_k that corresponds to the catalog threshold on G."""
    return float(snr_from_significance(thresh_sigma, k_eff))
