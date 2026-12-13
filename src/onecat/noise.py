"""Per-band noise: weight-map rms rescaled to the measured pixel noise, per weight region; clipped white noise.

The weight map of a drizzled mosaic gets the relative noise right but not its scale, and the scale differs between
regions of different depth. The weights are split into regions (multi-Otsu), and in each region the factor that
turns 1 / sqrt(weight) into the measured pixel noise is fitted to the negative half of the histogram of the
noise-normalized science pixels (sources are positive, so the negative half is noise). Same procedure as aperpy's
scaled chi-mean; the fit here fixes the mean at zero in every region (aperpy: in the first).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from astropy.stats import sigma_clipped_stats
from scipy.optimize import curve_fit
from skimage.filters import threshold_multiotsu

from onecat.logs import check

log = logging.getLogger(__name__)

OFFSET_LIMIT = 0.1   # background step between regions (detection sigma) above which region_noise_factors warns


@dataclass(frozen=True)
class NoiseFactors:
    """Weight-region thresholds (n_regions - 1 values) and one factor per region.

    With region_factors, the factor of a pixel is that of its exposure region (the band's region map, `Bands.regions`):
    region_factors[r] for region r, and factors[0] for pixels outside every region; thresholds are then empty.
    """

    thresholds: np.ndarray
    factors: np.ndarray
    region_factors: np.ndarray | None = None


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


def rescaled_rms(wht: np.ndarray, nf: NoiseFactors, regions: np.ndarray | None = None) -> np.ndarray:
    """Per-pixel rms: 1 / sqrt(wht) times the factor of its weight region, or of its exposure region when nf has
    region_factors (then `regions` must be the band's region map on the same pixels as wht); inf without data
    (float32)."""
    good = (wht > 0) & np.isfinite(wht)
    rms = 1.0 / np.sqrt(np.where(good, wht, 1.0))
    if nf.region_factors is None:
        region = np.clip(np.digitize(wht, nf.thresholds), 0, len(nf.factors) - 1)
        return np.where(good, rms * nf.factors[region], np.inf).astype(np.float32)
    if regions is None or np.shape(regions) != np.shape(wht):
        raise ValueError("noise factors per exposure region need the band's region map on the same pixels as the weights")
    rf = np.asarray(nf.region_factors, float)
    inside = (regions >= 0) & (regions < len(rf))
    f = np.where(inside, rf[np.where(inside, regions, 0)], nf.factors[0])
    return np.where(good, rms * f, np.inf).astype(np.float32)


@dataclass(frozen=True)
class RegionNoise:
    """Noise factor per exposure region (`region_noise_factors`).

    Attributes:
        factors: (R,) factor that turns the weight-map rms into the measured noise in each region; regions with too
            few blank pixels hold `fallback`.
        n_blank: (R,) blank pixels measured per region.
        measured: (R,) True where the region had enough blank pixels for its own factor.
        fallback: The factor measured over all blank pixels together.
        offsets: (R,) background offset of each region: median of z on blank sky over the region's factor, in units
            of the region's noise at the kernel scale (NaN where not measured). Diagnostic only, nothing subtracts it.
        offset_all: The same over all blank pixels together.
    """

    factors: np.ndarray
    n_blank: np.ndarray
    measured: np.ndarray
    fallback: float
    offsets: np.ndarray | None = None
    offset_all: float = float("nan")


def region_noise_factors(sci: np.ndarray, wht: np.ndarray, regions: np.ndarray, mask: np.ndarray | None = None,
                         kernel: np.ndarray | None = None, min_pixels: int = 20000, edge: int = 20) -> RegionNoise:
    """Factors that rescale 1 / sqrt(wht) to the measured noise, one per region of an exposure region map.

    The noise of a drizzled mosaic follows the sets of exposures that cover it (their read noise, 1/f residuals and
    calibration differ), not the weight: on UDS F250M the noise relative to the weight map steps by +-15% between
    regions of the same weight. In every region the factor is the lower-half sigma (median minus 15.87th percentile:
    faint sources only add to the upper half, and a background offset does not enter) of z = sci sqrt(wht) on blank
    sky. With a kernel, z is first filtered with kernel / ||kernel||, and the factor includes the pixel correlations
    at the scale of that kernel (white noise with a correct weight map gives 1 at any kernel).

    Args:
        sci: Science image.
        wht: Inverse-variance weight image (0 without data).
        regions: Region map, values 0 .. R - 1 (negative: no region), e.g. from `onecat.background.footprint_regions`
            or a rasterized mophongo PSF region map.
        mask: True on sources (the grown segmentation map); these pixels are not measured.
        kernel: Detection kernel at whose scale the noise is measured; None: the pixel noise.
        min_pixels: Blank pixels a region needs for its own factor; smaller regions take the factor of all blank pixels.
        edge: Pixels closer than this to the edge of the data are not measured (the filtered image mixes in zeros
            there).

    Returns:
        RegionNoise with one factor and one background offset per region.
    """
    from scipy import ndimage
    from scipy.signal import fftconvolve

    cov = (wht > 0) & np.isfinite(wht) & np.isfinite(sci)
    z = np.where(cov, sci, 0).astype(np.float32) * np.sqrt(np.where(cov, wht, 0)).astype(np.float32)
    if kernel is not None:
        k = np.asarray(kernel, np.float64)
        z = (fftconvolve(z, k, mode="same") / np.sqrt((k ** 2).sum())).astype(np.float32)
    regions = np.asarray(regions)
    blank = cov & (regions >= 0)
    if edge > 0:
        blank &= ndimage.distance_transform_edt(cov) > edge
    if mask is not None:
        blank &= ~np.asarray(mask, bool)
    n_reg = int(regions.max()) + 1 if (regions >= 0).any() else 0
    lab, v = regions[blank].astype(np.int64), z[blank]
    if len(v) < 1000:
        raise ValueError(f"only {len(v)} blank pixels: too few to measure the noise")
    order = np.lexsort((v, lab))
    lab_s, v_s = lab[order], v[order]
    start = np.searchsorted(lab_s, np.arange(n_reg))
    stop = np.searchsorted(lab_s, np.arange(n_reg), side="right")
    n_blank = stop - start
    v_all = np.sort(v)
    fallback = _lower_half_sigma(v_all)
    offset_all = float(v_all[len(v_all) // 2]) / fallback
    factors = np.full(n_reg, fallback)
    offsets = np.full(n_reg, np.nan)
    measured = n_blank >= min_pixels
    for r in np.nonzero(measured)[0]:
        s = v_s[start[r]:stop[r]]
        factors[r] = _lower_half_sigma(s)
        offsets[r] = float(s[len(s) // 2]) / factors[r]
    log.debug("region noise factors: %d of %d regions measured, %d blank pixels, factor of all blank pixels %.4f, "
              "offset of all blank pixels %+.4f sigma", int(measured.sum()), n_reg, len(v), fallback, offset_all)
    for r in range(n_reg):
        log.debug("  region %d: %d blank pixels, factor %.4f, offset %+.4f sigma%s", r, int(n_blank[r]), factors[r],
                  offsets[r], "" if measured[r] else " (too few pixels: factor of all blank pixels)")
    # The absolute offset depends on the source mask (UDS 4k F356W: -0.07 to +0.05 sigma between masks at 3 and 5
    # sigma), so only the steps between regions are checked.
    bad = np.nonzero(measured & (np.abs(offsets - offset_all) > OFFSET_LIMIT))[0]
    check(log, not len(bad),
          "background steps between exposure regions above %.2f sigma (offset of all blank pixels %+.3f; regions %s): "
          "a step of 0.1 sigma changes the false-detection rate at 5 sigma by a factor 1.7; check the background "
          "subtraction", OFFSET_LIMIT, offset_all, {int(r): round(float(offsets[r]), 3) for r in bad})
    check(log, n_blank[~measured].sum() <= 0.1 * len(v),
          "%.1f%% of the blank pixels lie in regions with fewer than %d blank pixels, which take the factor of all "
          "blank pixels (expected below 10%%: regions are at least 100 arcsec^2)", 100 * n_blank[~measured].sum() / len(v),
          min_pixels)
    if measured.any():
        rel = factors[measured] / np.median(factors[measured])
        check(log, bool(np.all((rel > 1 / 1.5) & (rel < 1.5))),
              "region noise factors range %.3f-%.3f times their median (expected within a factor of 1.5: steps "
              "between exposure sets are below 40%% on UDS); regions %s", rel.min(), rel.max(),
              np.nonzero(measured)[0][(rel <= 1 / 1.5) | (rel >= 1.5)].tolist())
    return RegionNoise(factors=factors, n_blank=n_blank, measured=measured, fallback=fallback, offsets=offsets,
                       offset_all=offset_all)


def region_rms(wht: np.ndarray, regions: np.ndarray, rn: RegionNoise) -> np.ndarray:
    """Per-pixel rms: 1 / sqrt(wht) times the factor of its region (`fallback` outside every region); inf without data
    (float32)."""
    good = (wht > 0) & np.isfinite(wht)
    regions = np.asarray(regions)
    f = np.where(regions >= 0, rn.factors[np.clip(regions, 0, len(rn.factors) - 1)] if len(rn.factors) else rn.fallback,
                 rn.fallback)
    rms = 1.0 / np.sqrt(np.where(good, wht, 1.0))
    return np.where(good, rms * f, np.inf).astype(np.float32)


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


def central(shape: tuple[int, int], size: int) -> tuple[slice, slice]:
    """The central size x size px of an image of the given shape (all of it where it is smaller)."""
    ny, nx = shape
    return (slice((ny - min(ny, size)) // 2, (ny + min(ny, size)) // 2),
            slice((nx - min(nx, size)) // 2, (nx + min(nx, size)) // 2))


def pixel_autocorrelation(z: np.ndarray, mask: np.ndarray, r: int = 6, size: int = 2048) -> np.ndarray:
    """rho (2r + 1, 2r + 1): autocorrelation of the normalized noise z = sci / rms on empty sky (mask True) at lags up
    to r px, rho[r, r] = 1, from pixel pairs that are both on empty sky, in the central size x size px of the image.
    Drizzled pixels are correlated over a few pixels; 6 px covers the detection kernel."""
    sl = central(z.shape, size)
    m = np.asarray(mask[sl], np.float64)
    zm = np.where(mask[sl], z[sl], 0.0).astype(np.float64)
    zm -= m * (zm.sum() / max(m.sum(), 1.0))
    power = lambda a: np.fft.fftshift(np.fft.irfft2(np.abs(np.fft.rfft2(a)) ** 2, s=a.shape))
    acf = power(zm) / np.maximum(power(m), 1.0)
    cy, cx = acf.shape[0] // 2, acf.shape[1] // 2
    return acf[cy - r:cy + r + 1, cx - r:cx + r + 1] / acf[cy, cx]


def correlation_factor(kernel: np.ndarray, rho: np.ndarray) -> float:
    """kappa: the noise of an image filtered with `kernel` over its value for independent pixels, for pixel noise with
    autocorrelation rho (pixel_autocorrelation). Closed form, no simulated noise:

        kappa^2 = sum_d A(d) rho(d) / A(0),   A(d) = sum_i K_i K_(i+d)  (the autocorrelation of the kernel)

    summed over the lags of rho."""
    from scipy.signal import fftconvolve

    k = np.asarray(kernel, np.float64)
    a = fftconvolve(k, k[::-1, ::-1])                            # A(d), lag 0 at the center
    r = rho.shape[0] // 2
    cy, cx = a.shape[0] // 2, a.shape[1] // 2
    pad = max(0, r - min(cy, cx))
    if pad:
        a = np.pad(a, pad)
        cy, cx = cy + pad, cx + pad
    return float(np.sqrt(max((a[cy - r:cy + r + 1, cx - r:cx + r + 1] * rho).sum() / a[cy, cx], 0.0)))


def coloring_kernel(rho: np.ndarray, size: int = 64) -> np.ndarray:
    """The kernel c whose convolution with unit white noise has the autocorrelation rho (pixel_autocorrelation):
    the inverse transform of the square root of the non-negative part of the power spectrum of rho. Same shape as
    rho, unit sum of squares (the pixel variance stays 1)."""
    r = rho.shape[0] // 2
    lo, hi = size // 2 - r, size // 2 + r + 1
    pad = np.zeros((size, size))
    pad[lo:hi, lo:hi] = rho
    psd = np.clip(np.fft.fft2(np.fft.ifftshift(pad)).real, 0.0, None)
    k = np.fft.fftshift(np.fft.ifft2(np.sqrt(psd)).real)[lo:hi, lo:hi]
    return k / np.sqrt((k ** 2).sum())


def colored_noise(rng: np.random.Generator, rmss: list[np.ndarray], kernels: list[np.ndarray | None],
                  clip: float = 5.0) -> list[np.ndarray]:
    """As white_noise (the same draws), each band's unit noise convolved with its coloring kernel before it is
    scaled by the rms: noise with the pixel correlations of the data. A kernel None leaves the band white."""
    from scipy.signal import fftconvolve

    out = []
    for r, k in zip(rmss, kernels, strict=True):
        z = rng.normal(0.0, 1.0, r.shape).astype(np.float32)
        if k is not None:
            z = fftconvolve(z, k, mode="same").astype(np.float32)
        f = np.isfinite(r)
        lim = clip * float(np.median(r[f])) if f.any() else 0.0
        out.append(np.where(f & (r <= lim), z * np.where(f, r, 0), 0).astype(np.float32))
    return out


def _lower_half_sigma(x_sorted: np.ndarray) -> float:
    """Median minus the 15.87th percentile of sorted values: the sigma of a Gaussian, from its lower half only."""
    n = len(x_sorted)
    return float(x_sorted[int(0.5 * n)] - x_sorted[int(0.15865 * n)])


def _negative_half_sigma(x: np.ndarray) -> float:
    """Width of a zero-mean Gaussian fitted to the negative half of the histogram of x (200 bins over +-6 sigma)."""
    _, _, std = sigma_clipped_stats(x, sigma=3.0)
    hist, edges = np.histogram(x, bins=200, range=(-6 * std, 6 * std))
    centers = 0.5 * (edges[1:] + edges[:-1])
    sel = centers < 0.05 * std
    gauss = lambda c, a, s: a * np.exp(-0.5 * (c / s) ** 2)
    (_, s), _ = curve_fit(gauss, centers[sel], hist[sel], p0=(0.9 * hist.max(), std))
    return float(abs(s))
