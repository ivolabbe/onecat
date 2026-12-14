"""PSF matching of the bands to one PSF, for the detection images that need it (stack filter, chi-mean).

The exact filter works on the native bands. The stack filter and the chi-mean need bands of one PSF: each band is
convolved with a matching kernel k_b (Wiener kernel with a Laplacian penalty, as aperpy's make_psfs.py). The
convolution changes the noise, so the weights of the matched bands are set for the detection kernel K:

    rms_m,b = rms_b x |K * k_b * c_b| / |K|

rms_b is the pixel rms of the native band (weight map times its pixel factors, DetectionImage.pixel_noise) and c_b the coloring kernel of
its pixel correlations (noise.coloring_kernel; a delta for white pixels). An image of the matched band smoothed with
K then has the noise the stack filter assumes, |K| / sqrt(weight).
"""
from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from onecat.bands import Bands
from onecat.noise import NoiseFactors, background_corrected, coloring_kernel, rescaled_rms
from onecat.significance import gaussian_kernel

log = logging.getLogger(__name__)


def matching_kernel(psf: np.ndarray, target: np.ndarray, regularization: float = 1e-4) -> np.ndarray:
    """The kernel that turns `psf` into `target` (photutils Wiener kernel, Laplacian penalty), unit sum."""
    from photutils.psf_matching import make_wiener_kernel

    k = make_wiener_kernel(np.asarray(psf, np.float64), np.asarray(target, np.float64),
                           regularization=regularization, penalty="laplacian")
    return k / k.sum()


def matching_kernels(psfs: Sequence[np.ndarray], target: int,
                     regularization: float | Sequence[float] = 1e-4) -> list[np.ndarray]:
    """One matching kernel per band to the PSF of band `target` (a delta for that band)."""
    reg = [regularization] * len(psfs) if np.isscalar(regularization) else list(regularization)
    out = []
    for i, p in enumerate(psfs):
        if i == target:
            k = np.zeros_like(p, dtype=np.float64)
            k[p.shape[0] // 2, p.shape[1] // 2] = 1.0
        else:
            k = matching_kernel(p, psfs[target], reg[i])
        out.append(k)
    return out


def matched_noise_factor(kernel: np.ndarray, matching: np.ndarray, rho: np.ndarray | None) -> float:
    """|K * k_b * c_b| / |K|: the noise of the matched band smoothed with the detection kernel K over that of
    independent pixels of the native rms smoothed with K."""
    from scipy.signal import fftconvolve

    k = np.asarray(kernel, np.float64)
    f = fftconvolve(k, np.asarray(matching, np.float64))
    if rho is not None:
        f = fftconvolve(f, coloring_kernel(rho))
    return float(np.sqrt((f ** 2).sum() / (k ** 2).sum()))


def matched_bands(bands: Bands, kernels: Sequence[np.ndarray], noise: Sequence[NoiseFactors],
                  rho: Sequence[np.ndarray | None] | None = None, kernel_fwhm: float = 4.0
                  ) -> tuple[Bands, np.ndarray]:
    """The PSF-matched bands (in memory) and the noise factor of every band.

    Args:
        bands: the native bands.
        kernels: one matching kernel per band (matching_kernels).
        noise: the pixel-noise factors of the native bands (DetectionImage.pixel_noise).
        rho: pixel autocorrelation per band (DetectionImage.pixel_noise), or None for independent pixels.
        kernel_fwhm: FWHM (px) of the Gaussian detection kernel the weights are set for.

    Returns:
        (Bands with science = native * k_b and weight = 1 / rms_m^2 (0 without data), the factors rms_m / rms_b).
    """
    from scipy.signal import fftconvolve

    det_kernel = gaussian_kernel(kernel_fwhm)
    scis, whts, factors = {}, {}, []
    for i, name in enumerate(bands.names):
        sci, wht = bands.read_band(i)
        sci = background_corrected(sci, noise[i], bands.region_window(i), wht)
        good = (wht > 0) & np.isfinite(wht) & np.isfinite(sci)
        f = matched_noise_factor(det_kernel, kernels[i], None if rho is None else rho[i])
        rms = rescaled_rms(wht, noise[i], bands.region_window(i)) * f
        m = fftconvolve(np.where(good, sci, 0.0), kernels[i], mode="same")
        scis[name] = np.where(good, m, 0.0).astype(np.float32)
        whts[name] = np.where(good, 1.0 / np.where(good, rms, 1.0) ** 2, 0.0).astype(np.float32)
        factors.append(f)
    log.info("PSF-matched bands: rms_m / rms per band %s", {b: round(f, 3) for b, f in zip(bands.names, factors)})
    return Bands.from_arrays(scis, whts=whts), np.array(factors)
