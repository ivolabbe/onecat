"""aperpy's noise renormalization (aperpy build_detection.scaled_chi_mean), for comparisons with onecat's noise models.

The steps of aperpy, unchanged: the nonzero weights are split into nreg classes by multi-Otsu; rms = 1/sqrt(wht) is
normalized to its smallest value; in every class a Gaussian is fitted (LevMar) to the histogram of sci / rms_norm
(200 bins over +-6 clipped sigma) below 0.05 sigma, with its mean fixed at 0 in the first class only; the factor of a
class is the fitted sigma over the smallest rms, and the rms of a pixel is multiplied by the factor of its class.
"""
import numpy as np
from astropy.modeling.fitting import LevMarLSQFitter
from astropy.modeling.models import Gaussian1D
from astropy.stats import sigma_clipped_stats
from skimage.filters import threshold_multiotsu


def aperpy_factors(sci: np.ndarray, wht: np.ndarray, use: np.ndarray | None = None,
                   nreg: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """aperpy's class thresholds (on the weights) and factors, from the pixels in `use` (default: all)."""
    use = np.ones(wht.shape, bool) if use is None else use
    thresholds = threshold_multiotsu(wht[use & (wht != 0)], nreg)
    regions = np.digitize(wht, bins=thresholds) + 1
    regions[wht == 0] = 0
    rms = np.where((wht == 0) | np.isnan(wht), np.inf, 1. / np.sqrt(np.where(wht > 0, wht, 1))).astype(np.float32)
    rms_norm_value = float(np.min(rms[(regions != 0) & use]))
    sci_norm = sci / (rms / rms_norm_value)
    factors = []
    for i in range(1, nreg + 1):
        v = sci_norm[(regions == i) & use]
        _, _, std_est = sigma_clipped_stats(v)
        hist1, bins = np.histogram(v, bins=200, range=[-6 * std_est, 6 * std_est])
        centers = (bins[1:] + bins[:-1]) / 2.
        model = Gaussian1D(amplitude=np.max(hist1) * 0.9, mean=0, stddev=1.0 * std_est)
        if i == 1:
            model.mean.fixed = True
        sel = centers < 0.05 * std_est
        fit = LevMarLSQFitter()(model, centers[sel], hist1[sel])
        factors.append(float(fit.stddev.value) / rms_norm_value)
    return np.asarray(thresholds), np.asarray(factors)


def aperpy_rms(wht: np.ndarray, thresholds: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """1/sqrt(wht) times the factor of each pixel's weight class; inf without data."""
    regions = np.clip(np.digitize(wht, bins=thresholds), 0, len(factors) - 1)
    good = (wht > 0) & np.isfinite(wht)
    return np.where(good, factors[regions] / np.sqrt(np.where(good, wht, 1)), np.inf).astype(np.float32)
