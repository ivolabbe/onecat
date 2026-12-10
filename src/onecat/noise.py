"""Per-band noise: weight-map rms rescaled to the measured pixel noise, per weight region; clipped white noise.

The weight map of a drizzled mosaic gets the relative noise right but not its scale, and the scale differs between
regions of different depth. The weights are split into regions (multi-Otsu), and in each region the factor that
turns 1 / sqrt(weight) into the measured pixel noise is fitted to the negative half of the histogram of the
noise-normalized science pixels (sources are positive, so the negative half is noise). Same procedure as aperpy's
scaled chi-mean; the fit here fixes the mean at zero in every region (aperpy: in the first).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.stats import sigma_clipped_stats
from scipy.optimize import curve_fit
from skimage.filters import threshold_multiotsu


@dataclass(frozen=True)
class NoiseFactors:
    """Weight-region thresholds (n_regions - 1 values) and one factor per region."""

    thresholds: np.ndarray
    factors: np.ndarray


def noise_factors(sci: np.ndarray, wht: np.ndarray, n_regions: int = 3) -> NoiseFactors:
    """Factors that rescale 1 / sqrt(wht) to the measured pixel noise, per weight region.

    Args:
        sci: background-subtracted science image.
        wht: inverse-variance weight image (0 without data).
        n_regions: number of weight regions; fewer if the weights take too few distinct values.

    Returns:
        NoiseFactors with the region thresholds (on the weights) and the factors, lowest weights first.
    """
    good = (wht > 0) & np.isfinite(wht) & np.isfinite(sci)
    if good.sum() < 1000:
        raise ValueError(f"only {good.sum()} pixels with data: too few to measure the noise")
    w = wht[good]
    thresholds = np.array([])
    for n in range(n_regions, 1, -1):
        try:
            thresholds = threshold_multiotsu(w, n)
            break
        except ValueError:
            continue
    region = np.digitize(w, thresholds)
    rms = 1.0 / np.sqrt(w)
    ref = rms.min()
    x = sci[good] * ref / rms                            # noise-normalized to the deepest pixel
    factors = []
    for r in range(len(thresholds) + 1):
        factors.append(_negative_half_sigma(x[region == r]) / ref)
    return NoiseFactors(thresholds=np.asarray(thresholds, float), factors=np.array(factors))


def rescaled_rms(wht: np.ndarray, nf: NoiseFactors) -> np.ndarray:
    """Per-pixel rms: 1 / sqrt(wht) times the factor of its weight region; inf without data (float32)."""
    good = (wht > 0) & np.isfinite(wht)
    rms = 1.0 / np.sqrt(np.where(good, wht, 1.0))
    region = np.clip(np.digitize(wht, nf.thresholds), 0, len(nf.factors) - 1)
    return np.where(good, rms * nf.factors[region], np.inf).astype(np.float32)


def white_noise(rng: np.random.Generator, rmss: list[np.ndarray], clip: float = 5.0) -> list[np.ndarray]:
    """White noise of each band's per-pixel rms; zero without data and where the rms exceeds clip times the band's
    median (weight-map edges, rms up to 1e5 times the median, whose draws PSF matching or smoothing would spread into
    false peaks). One full-size draw per band, in order, so the random state advances the same for any clip."""
    out = []
    for r in rmss:
        z = rng.normal(0.0, 1.0, r.shape).astype(np.float32)
        f = np.isfinite(r)
        lim = clip * float(np.median(r[f])) if f.any() else 0.0
        out.append(np.where(f & (r <= lim), z * np.where(f, r, 0.0), 0.0).astype(np.float32))
    return out


def _negative_half_sigma(x: np.ndarray) -> float:
    """Width of a zero-mean Gaussian fitted to the negative half of the histogram of x (200 bins over +-6 sigma)."""
    _, _, std = sigma_clipped_stats(x, sigma=3.0)
    hist, edges = np.histogram(x, bins=200, range=(-6 * std, 6 * std))
    centers = 0.5 * (edges[1:] + edges[:-1])
    sel = centers < 0.05 * std
    gauss = lambda c, a, s: a * np.exp(-0.5 * (c / s) ** 2)
    (_, s), _ = curve_fit(gauss, centers[sel], hist[sel], p0=(0.9 * hist.max(), std))
    return float(abs(s))
