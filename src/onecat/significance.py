"""Smoothing, noise and significance of template images.

Each matched stack D_k is smoothed with one Gaussian kernel and divided by its measured smoothed noise sigma_k:
S_k = (kernel * D_k) / sigma_k. The maximum over K templates, S_max, is mapped to a unit-normal significance

    G = Phi^-1(Phi(S_max)^K_eff),

where K_eff, the effective number of independent templates, follows from the template correlations that the weight
maps set: K_eff = ln(1/2) / ln Phi(median of the maximum of K correlated unit normals). Noise comes from the weight maps
only (rms = 1/sqrt(wht)): each D_k has unit variance per pixel, so sigma_k = ||K||_2 for every template; no noise is
measured on the data, whose faint sources would inflate it for broad templates. A catalog threshold t on G
corresponds to the single-template threshold t_flag = Phi^-1(Phi(t)^(1/K_eff)) on each S_k.
"""
from __future__ import annotations

import numpy as np
from astropy.convolution import Gaussian2DKernel
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import convolve, convolve1d
from scipy.special import log_ndtr, ndtri


def gaussian_kernel(fwhm: float = 3.5, size: int | None = None) -> np.ndarray:
    """Unit-sum Gaussian kernel of the given FWHM (px), as the MINERVA release builds it (sigma = FWHM / 2.35)."""
    kw = {} if size is None else {"x_size": size, "y_size": size}
    return np.asarray(Gaussian2DKernel(x_stddev=fwhm / 2.35, factor=1, **kw), np.float32)


def separable_factor(kernel: np.ndarray) -> np.ndarray | None:
    """k1 with kernel = outer(k1, k1) (a sampled circular Gaussian factors this way), or None if it does not."""
    k = np.asarray(kernel, np.float64)
    if k.ndim != 2 or k.shape[0] != k.shape[1] or k.shape[0] % 2 == 0:
        return None
    c = k.shape[0] // 2
    if not k[c, c] > 0:
        return None
    k1 = k[c] / np.sqrt(k[c, c])
    return k1 if np.allclose(np.outer(k1, k1), k, rtol=0.0, atol=1e-6 * k[c, c]) else None


def smooth(d: np.ndarray, kernel: np.ndarray, separable: bool = False) -> np.ndarray:
    """kernel * d with zero outside the data; -inf where d has no data (d = -inf). float32.

    separable: if the kernel factors into outer(k1, k1), convolve the rows and the columns with k1 (19 times faster
    for the 13 x 13 px detection kernel on a 321 px stamp; equal to the 2-D convolution within float32 rounding,
    6e-8 for unit noise). The default keeps the 2-D convolution."""
    valid = np.isfinite(d)
    k1 = separable_factor(kernel) if separable else None
    if k1 is None:
        sm = convolve(np.where(valid, d, 0.0).astype(np.float32), kernel, mode="constant", cval=0.0)
    else:
        rows = convolve1d(np.where(valid, d, 0.0).astype(np.float32), k1, axis=0, mode="constant", cval=0.0)
        sm = convolve1d(rows, k1, axis=1, mode="constant", cval=0.0)
    return np.where(valid, sm, -np.inf).astype(np.float32)


def robust_sigma(values: np.ndarray) -> float:
    """Sigma-clipped (3 sigma) standard deviation of the finite values."""
    v = values[np.isfinite(values)]
    if v.size < 100:
        raise ValueError(f"only {v.size} finite values: too few to measure a noise")
    return float(sigma_clipped_stats(v, sigma=3.0)[2])


def kernel_norm(kernel: np.ndarray) -> float:
    """||K||_2: the noise of a unit-variance white-noise image smoothed with the kernel."""
    return float(np.sqrt(np.sum(np.asarray(kernel, float) ** 2)))


def effective_templates_weights(weights: np.ndarray, ivar: np.ndarray, n_draws: int = 64, seed: int = 0) -> float:
    """K_eff from the weight maps alone: the S_k at a pixel are unit normals with correlations set by the template
    weights t_k and the band inverse variances (corr(S_k, S_l) = u_k . u_l with u_k = t_k sqrt(ivar) / |t_k sqrt(ivar)|;
    the common smoothing kernel does not change it). Monte Carlo over the given pixels: the median of the maximum,
    then K_eff = ln(1/2) / ln Phi(median).

    Args:
        weights: (K, N) template weights.
        ivar: (P, N) band inverse variances (1 / rms^2 from the weight maps; 0 without data) at P sample pixels.
    """
    rng = np.random.default_rng(seed)
    a = np.asarray(weights, float)[None, :, :] * np.sqrt(np.asarray(ivar, float))[:, None, :]       # (P, K, N)
    norm = np.sqrt((a ** 2).sum(axis=2, keepdims=True))
    u = np.where(norm > 0, a / np.where(norm > 0, norm, 1.0), 0.0)
    z = rng.standard_normal((a.shape[0], n_draws, a.shape[2]))
    s = np.einsum("pkn,pmn->pmk", u, z)
    s = np.where((norm[:, None, :, 0] > 0), s, -np.inf)                                                # no data: out
    smax = s.max(axis=2)
    return effective_templates(smax[np.isfinite(smax)])


def effective_templates(negated_max: np.ndarray) -> float:
    """K_eff from the maximum of the negated S_k: the number of independent unit normals with the same median maximum."""
    med = float(np.median(negated_max[np.isfinite(negated_max)]))
    return max(1.0, float(np.log(0.5) / log_ndtr(med)))


def gaussianize(smax: np.ndarray, k_eff: float) -> np.ndarray:
    """G = Phi^-1(Phi(S_max)^K_eff), float32; 0 where S_max has no data.

    Computed in float64; where a tail underflows, asymptotic forms keep G finite, monotonic and of the sign of
    S_max: sqrt(S_max^2 - 2 ln K_eff) in the upper tail (S_max above ~38), the inverse of the lower-tail asymptote of
    Phi where Phi(S_max)^K_eff underflows (S_max below ~ -10).
    """
    d = np.where(np.isfinite(smax), np.asarray(smax, np.float64), 0.0)
    logcdf = k_eff * log_ndtr(d)
    low = logcdf < np.log(0.5)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        g = np.where(low, ndtri(np.exp(np.minimum(logcdf, 0.0))), -ndtri(-np.expm1(logcdf)))
        upper = np.sqrt(np.maximum(d ** 2 - 2.0 * np.log(k_eff), 0.0))
    g = np.where(np.isfinite(g), g, np.where(d > 0, upper, _lower_tail_ndtri(logcdf)))
    return np.where(np.isfinite(smax), g, 0.0).astype(np.float32)


def _lower_tail_ndtri(logcdf: np.ndarray) -> np.ndarray:
    """x with log Phi(x) = logcdf far in the lower tail (logcdf below ~ -700, where exp underflows):
    -sqrt(2 y - ln(4 pi y)), y = -logcdf, from log Phi(x) ~ -x^2 / 2 - ln(-x sqrt(2 pi))."""
    y = np.maximum(-np.asarray(logcdf, np.float64), 10.0)                       # only used far in the tail
    return -np.sqrt(2.0 * y - np.log(4.0 * np.pi * y))


def snr_from_significance(g: np.ndarray | float, k_eff: float) -> np.ndarray:
    """The inverse of gaussianize: S_max = Phi^-1(Phi(G)^(1/K_eff)), the matched-filter S/N of the best template.

    Computed in float64; in the far upper tail the asymptotic form sqrt(G^2 + 2 ln K_eff) is used, in the far lower
    tail (G below ~ -38 sqrt(K_eff)) the lower-tail asymptote of Phi, so S_max keeps the sign of G.
    """
    x = np.asarray(g, np.float64)
    logcdf = log_ndtr(x) / k_eff
    low = logcdf < np.log(0.5)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        s = np.where(low, ndtri(np.exp(np.minimum(logcdf, 0.0))), -ndtri(-np.expm1(logcdf)))
        upper = np.sqrt(x ** 2 + 2.0 * np.log(k_eff))
    return np.where(np.isfinite(s), s, np.where(x > 0, upper, _lower_tail_ndtri(logcdf)))


def flag_threshold(thresh_sigma: float, k_eff: float) -> float:
    """The single-template threshold on S_k that corresponds to the catalog threshold on G."""
    return float(snr_from_significance(thresh_sigma, k_eff))
