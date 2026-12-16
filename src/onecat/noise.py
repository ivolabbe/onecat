"""Per-band noise: the weight-map rms rescaled to the measured noise, per overlap region or per weight class; the
one blank-sky function (blank_sky, lower_half_sigma), the native bad-pixel cut, the matched-filter S/N; pixel
autocorrelation and colored noise for simulations; clipped white noise.

The weight map of a drizzled mosaic gets the relative noise right but not its scale, and the scale differs between the
sets of exposures that cover a pixel (the overlap regions of a regionmap region map). Detection's noise
"overlap_regions" (onecat.detimage.measure_region_noise) measures one factor per overlap region on the matched-filter
S/N of the band's kernel on blank sky (region_noise_factors), with no absolute scale of the weights; "classes" does
the same per class of weight (weight_classes) or of exposure time. aperpy_factors reproduces aperpy's renormalization (Gaussian fit to
the negative half of the pixel histogram per weight class, at the pixel scale; detection noise "aperpy").
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from astropy.stats import sigma_clipped_stats
from scipy.optimize import curve_fit
from skimage.filters import threshold_multiotsu

from onecat.logs import check
from onecat.parallel import thread_map, threads_for

log = logging.getLogger(__name__)

LOWER = 0.15865     # 15.87th percentile: median minus it is the sigma of a Gaussian (lower_half_sigma)
CLIP_LOW = 5.0      # blank_sky: pixels below median - CLIP_LOW x width are junk
CLIP_HIGH = 3.5     # blank_sky: pixels above median + CLIP_HIGH x width are sources
CLIP_GROW = 3       # blank_sky: px by which both clips grow
BAD_PIXEL_SIGMA = 5.0   # bad_pixel_cut: native pixels below median - this x width are bad
BAD_PIXEL_MAX = 0.01    # bad_pixel_cut: a larger bad fraction is unexpected (warning)
REGION_MIN_PIXELS = 40000   # blank pixels a region needs for its own noise factor: its sampling error is then ~2.5%
ACF_SIZE = 2048     # px: central part of the image on which the pixel autocorrelation is measured

OFFSET_LIMIT = 0.1   # background step between regions (detection sigma) above which region_noise_factors warns


@dataclass(frozen=True)
class NoiseFactors:
    """Noise factors of one band: weight-class thresholds (n_classes - 1 values) and one factor per class, or one
    factor per overlap region.

    With region_factors, the factor of a pixel is that of its overlap region (the band's region map, `Bands.regions`):
    region_factors[r] for region r, and factors[0] for pixels outside every region; thresholds are then empty. With
    region_sky, the sky of every overlap region (region_sky[r], RegionNoise.sky) or, with thresholds, of every weight
    class (region_sky[c]) is subtracted from the science pixels in every detection build (background_map).
    """

    thresholds: np.ndarray
    factors: np.ndarray
    region_factors: np.ndarray | None = None
    region_sky: np.ndarray | None = None   # sky per overlap region or weight class, subtracted for detection (science units)


def lower_half_sigma(values: np.ndarray) -> tuple[float, float]:
    """(median, sigma) of values from their lower half only: sigma = median - 15.87th percentile. Faint sources add
    to the upper half only. On a mock of correlated noise it scatters 8% less than the MAD of the lower half
    ((median - 25th percentile) / 0.6745) and is biased 0.3 points less by faint sources."""
    v = np.asarray(values)
    if v.size < 100:
        raise ValueError(f"only {v.size} values: too few for a width")
    q, med = np.percentile(v, [100 * LOWER, 50.0])
    return float(med), float(med - q)


def group_order(labels: np.ndarray, values: np.ndarray | None = None) -> np.ndarray:
    """Indices that sort `labels` (>= 0) ascending and, with `values`, each label's values ascending: the sorted
    labels and values of np.lexsort((values, labels)), 5-100 times faster (one sort of the values, then a stable radix
    sort of labels below 65536 as uint16)."""
    order = np.argsort(values) if values is not None else np.arange(len(labels))
    lab = np.asarray(labels)[order]
    if len(lab) and lab.min() >= 0 and lab.max() < 65536:
        lab = lab.astype(np.uint16)
    return order[np.argsort(lab, kind="stable")]


def group_runs(sorted_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ids, start, count) of the runs of equal values in sorted labels: np.unique(..., return_index=True,
    return_counts=True) without sorting again."""
    lab = np.asarray(sorted_labels)
    if not len(lab):
        return lab[:0], np.zeros(0, np.int64), np.zeros(0, np.int64)
    start = np.r_[0, np.flatnonzero(lab[1:] != lab[:-1]) + 1]
    return lab[start], start, np.diff(np.r_[start, len(lab)])


@dataclass(frozen=True)
class BlankSky:
    """The blank sky of an image (blank_sky).

    Attributes:
        mask: True on blank sky (valid pixels outside both grown clips).
        median, width: median and lower-half sigma (lower_half_sigma) of the image on the blank sky.
        n_pass: passes after pass 0.
        converged: the width changed by less than the tolerance in the last pass.
    """

    mask: np.ndarray
    median: float
    width: float
    n_pass: int
    converged: bool


def blank_sky(image: np.ndarray, valid: np.ndarray, low: float = CLIP_LOW, high: float = CLIP_HIGH,
              grow: int = CLIP_GROW, max_pass: int = 10, tol: float = 1e-3) -> BlankSky:
    """Blank sky of an image whose noise level is not known.

    Pass 0 takes the median and the lower-half width (lower_half_sigma) of all valid pixels, without any mask. Every next
    pass leaves out the pixels above median + high x width (sources) and below median - low x width (junk), both grown
    by `grow` px, and measures the median and width again on the valid pixels that remain, until the width changes by
    less than `tol` (relative). No absolute level enters: a constant factor in the image changes the width by that
    factor and leaves the mask the same.

    On a mock of correlated noise at the 4 px kernel scale (onecat.noisemock) the width is within 0.2% of the truth on
    pure noise and with 1% of junk pixels; faint sources below the clip widen it by 1.6% (sources above 1 sigma on 5%
    of the pixels) to 3.2% (11%). A one-sided clip at 3 sigma grown 5 px biased pure noise by -1.0%.

    Args:
        image: The image (e.g. a smoothed S/N); its values outside `valid` are not used.
        valid: Pixels that may be measured (data, away from the edges).
        low: Clip below the median, in units of the width.
        high: Clip above the median, in units of the width.
        grow: Pixels by which both clips grow (scipy binary_dilation, cross-shaped steps).
        max_pass: Passes after pass 0.
        tol: Relative change of the width at which the passes stop.
    """
    from scipy import ndimage

    valid = np.asarray(valid, bool)
    if valid.sum() < 1000:
        raise ValueError(f"only {int(valid.sum())} valid pixels: too few for the blank sky")
    med, width = lower_half_sigma(image[valid])
    if not width > 0:
        raise ValueError(f"width {width} of the valid pixels: the image is constant there")
    mask, converged, n_pass = valid, False, 0
    for n_pass in range(1, max_pass + 1):
        out = (image > med + high * width) | (image < med - low * width)
        if grow:                                       # in strips: each iteration reaches one row further
            out = _by_strips(lambda o: ndimage.binary_dilation(o, iterations=grow), [out], grow, bool)
        mask = valid & ~out
        if mask.sum() < 1000:
            raise ValueError(f"pass {n_pass}: only {int(mask.sum())} blank pixels left")
        med_new, width_new = lower_half_sigma(image[mask])
        converged = abs(width_new / width - 1) < tol
        med, width = med_new, width_new
        if converged:
            break
    check(log, converged, "blank sky: the width still changed by more than %.1g after %d passes", tol, n_pass)
    return BlankSky(mask=mask, median=med, width=width, n_pass=n_pass, converged=converged)


def bad_pixel_cut(sci: np.ndarray, wht: np.ndarray, sigma: float = BAD_PIXEL_SIGMA) -> float:
    """Native S/N sci sqrt(wht) below which a pixel is bad: its median - sigma x its lower-half width (lower_half_sigma) over
    all pixels with data, without a mask.

    Measured on native pixels, before any smoothing, where a bad pixel is still a single pixel; smoothed, it would
    spread into a dip of the kernel's size with shallow wings that no clip removes. No real source is that negative in
    one pixel. `Bands.remove_bad_pixels` gives these pixels weight 0 in every build.
    """
    good = (wht > 0) & np.isfinite(wht) & np.isfinite(sci)
    if good.sum() < 1000:
        raise ValueError(f"only {int(good.sum())} pixels with data: too few for the bad-pixel cut")
    med, width = lower_half_sigma(sci[good] * np.sqrt(wht[good]))
    cut = med - sigma * width
    frac = float(np.mean(sci[good] * np.sqrt(wht[good]) < cut))
    check(log, frac <= BAD_PIXEL_MAX, "%.2f%% of the pixels with data are below the bad-pixel cut (%.1f sigma; "
          "expected below %.0f%%: isolated bad pixels); check the science and weight images", 100 * frac, sigma,
          100 * BAD_PIXEL_MAX)
    return cut


def weight_classes(wht: np.ndarray, n_classes: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Classes of weight: multi-Otsu thresholds on the weights with data (n_classes, fewer when the weights do not
    split that far) and the class of every pixel (0: lowest weights; -1 without data).

    Returns:
        (thresholds, labels): n - 1 thresholds on the weights and an int32 class map.
    """
    good = (wht > 0) & np.isfinite(wht)
    if good.sum() < 1000:
        raise ValueError(f"only {good.sum()} pixels with data: too few for weight classes")
    thresholds = np.array([])
    for n in range(n_classes, 1, -1):
        try:
            thresholds = np.asarray(threshold_multiotsu(wht[good], n), float)
            break
        except ValueError:
            continue
    labels = np.where(good, np.digitize(np.where(good, wht, 0.0), thresholds), -1).astype(np.int32)
    return thresholds, labels


def aperpy_factors(sci: np.ndarray, wht: np.ndarray, n_classes: int = 2) -> NoiseFactors:
    """aperpy's pixel-noise factors per weight class (build_detection.scaled_chi_mean, MINERVA branch): for comparison.

    The weights split into n_classes by multi-Otsu (aperpy's driver default: 2); in each class a Gaussian is fitted
    to the histogram bins below +0.05 std of sci sqrt(wht) (normalized to the deepest pixel; std from a 3 sigma
    clip), with the mean fixed at 0 in the lowest-weight class and free in the others, as aperpy. The factors turn
    1 / sqrt(wht) into the noise of single pixels: drizzled pixels correlate, so at a detection kernel the noise is
    kappa (about 1.8 on NIRCam LW at 40 mas) times larger. On UDS 2k they match aperpy's own code to 1%.

    Returns:
        NoiseFactors with the class thresholds (on the weights) and the factors, lowest weights first.
    """
    good = (wht > 0) & np.isfinite(wht) & np.isfinite(sci)
    if good.sum() < 1000:
        raise ValueError(f"only {good.sum()} pixels with data: too few to measure the noise")
    w = wht[good]
    thresholds, labels = weight_classes(np.where(good, wht, 0.0), n_classes)
    cls = labels[good]
    rms = 1.0 / np.sqrt(w)
    ref = rms.min()
    x = sci[good] * ref / rms                            # noise-normalized to the deepest pixel
    factors = [_negative_half_sigma(x[cls == c], fix_mean=c == 0) / ref for c in range(len(thresholds) + 1)]
    return NoiseFactors(thresholds=np.asarray(thresholds, float), factors=np.array(factors))


def rescaled_rms(wht: np.ndarray, nf: NoiseFactors, regions: np.ndarray | None = None) -> np.ndarray:
    """Per-pixel rms: 1 / sqrt(wht) times the factor of its weight region, or of its exposure region when nf has
    region_factors (then `regions` must be the band's region map on the same pixels as wht); inf without data
    (float32)."""
    good = (wht > 0) & np.isfinite(wht)
    rms = 1.0 / np.sqrt(np.where(good, wht, 1.0))
    if nf.region_factors is None:
        region = np.clip(np.digitize(wht, nf.thresholds), 0, len(nf.factors) - 1)
        return np.where(good, rms * np.asarray(nf.factors, np.float32)[region], np.inf).astype(np.float32)
    if regions is None or np.shape(regions) != np.shape(wht):
        raise ValueError("noise factors per exposure region need the band's region map on the same pixels as the weights")
    rf = np.asarray(nf.region_factors, np.float32)
    inside = (regions >= 0) & (regions < len(rf))
    f = np.where(inside, rf[np.where(inside, regions, 0)], np.float32(nf.factors[0]))
    return np.where(good, rms * f, np.inf).astype(np.float32)


@dataclass(frozen=True)
class RegionNoise:
    """Noise factor per exposure region (`region_noise_factors`).

    Attributes:
        factors: (R,) factor that turns the weight-map rms into the measured noise in each region; a region with too
            few blank pixels takes the factor of its nearest measured region (`neighbor`), `fallback` without one.
        n_blank: (R,) blank pixels measured per region.
        measured: (R,) True where the region had enough blank pixels for its own factor and level.
        fallback: The factor measured over all blank pixels together.
        neighbor: (R,) region whose factor and level each region takes: the region itself where measured, else the
            measured region nearest to most of its pixels (nearest_measured; -1: no pixels or none measured).
        offsets: (R,) background offset of each region: median of z on blank sky over the region's factor, in units
            of the region's noise at the kernel scale (NaN where not measured).
        offset_all: The same over all blank pixels together.
        levels: (R,) background level of each region in science units: the median on blank sky of the kernel's
            flux estimate K * (sci wht) / (K * wht) (matched_flux; NaN where not measured).
        level_all: The same over all blank pixels together.
    """

    factors: np.ndarray
    n_blank: np.ndarray
    measured: np.ndarray
    fallback: float
    neighbor: np.ndarray
    offsets: np.ndarray | None = None
    offset_all: float = float("nan")
    levels: np.ndarray | None = None
    level_all: float = float("nan")

    def sky(self) -> np.ndarray:
        """(R,) sky of every region in science units, subtracted before detection: the region's level on blank sky
        (`levels`), the level of its nearest measured region (`neighbor`) where it has too few blank pixels, and the
        level of all blank pixels where no region is measured. After the subtraction the median of every region's
        blank sky is 0, so a sky that every band shares does not add up in the detection image."""
        n = len(self.levels)
        lev = np.where(self.neighbor >= 0, self.levels[np.clip(self.neighbor, 0, max(n - 1, 0))], np.nan)
        return np.where(np.isfinite(lev), lev, self.level_all)


def nearest_measured(regions: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """For every region, the measured region nearest to most of its pixels.

    Every pixel of a region that is not measured takes the label of the nearest pixel of a measured region (Euclidean
    distance transform); the region takes the label most of its pixels took. A sliver between two exposure sets so
    goes to the set it mostly borders.

    Args:
        regions: Region map, values 0 .. R - 1 (negative: no region).
        measured: (R,) True for regions with their own measurement.

    Returns:
        (R,) int: the region itself where measured, its nearest measured region where not, -1 for regions without
        pixels or when no region is measured.
    """
    from scipy import ndimage

    n_reg = len(measured)
    near = np.where(measured, np.arange(n_reg), -1)
    if not measured.any() or measured.all():
        return near
    lab = np.asarray(regions)
    inside = lab >= 0
    in_measured = inside & measured[np.clip(lab, 0, n_reg - 1)]
    idx = ndimage.distance_transform_edt(~in_measured, return_distances=False, return_indices=True)
    todo = inside & ~in_measured
    src = lab[idx[0][todo], idx[1][todo]].astype(np.int64)
    key, count = np.unique(lab[todo].astype(np.int64) * n_reg + src, return_counts=True)
    reg, nb = key // n_reg, key % n_reg
    order = np.lexsort((-count, reg))                          # per region, its most frequent neighbor first
    first = np.r_[True, reg[order][1:] != reg[order][:-1]]
    near[reg[order][first]] = nb[order][first]
    return near


def region_noise_factors(sci: np.ndarray, wht: np.ndarray, regions: np.ndarray, mask: np.ndarray | None = None,
                         kernel: np.ndarray | None = None, min_pixels: int = REGION_MIN_PIXELS, edge: int = 20,
                         footprint: np.ndarray | None = None) -> RegionNoise:
    """Factors that rescale 1 / sqrt(wht) to the measured noise, one per region of an exposure region map.

    The noise of a drizzled mosaic follows the sets of exposures that cover it (their read noise, 1/f residuals and
    calibration differ), not the weight: on UDS F250M the noise relative to the weight map steps by +-15% between
    regions of the same weight. In every region the factor is the lower-half sigma (lower_half_sigma: faint sources only add
    to the upper half, and a background offset does not enter) of z on blank sky. Without a kernel z = sci sqrt(wht),
    the pixel noise. With a kernel z is the band's matched-filter S/N for rms = 1 / sqrt(wht),
    z = K * (sci wht) / sqrt(K^2 * wht) (onecat.matched: N / sqrt(W)), the S/N that detection thresholds; the factor
    then includes the pixel correlations at the scale of that kernel (white noise with a correct weight map gives 1 at
    any kernel, also next to pixels without data).

    Args:
        sci: Science image.
        wht: Inverse-variance weight image (0 without data).
        regions: Region map, values 0 .. R - 1 (negative: no region), e.g. from `onecat.background.footprint_regions`
            or a rasterized regionmap exposure region map.
        mask: True on sources (the grown segmentation map); these pixels are not measured.
        kernel: Detection kernel at whose scale the noise is measured; None: the pixel noise.
        min_pixels: Blank pixels a region needs for its own factor and level; smaller regions take those of their
            nearest measured region.
        edge: Pixels closer than this to the edge of the data are not measured (the filtered image mixes in zeros
            there).
        footprint: Pixels with data (default wht > 0); the edge is the border of the footprint with its holes
            filled (footprint_inner): pixels without weight inside it are no edge, matched_snr normalizes around them.

    Returns:
        RegionNoise with one factor, one background offset and one sky level per region.
    """

    cov = (wht > 0) & np.isfinite(wht) & np.isfinite(sci)
    z = matched_snr(sci, wht, kernel)
    flux = matched_flux(sci, wht, kernel)
    regions = np.asarray(regions)
    blank = cov & (regions >= 0)
    if edge > 0:
        blank &= footprint_inner(cov if footprint is None else np.asarray(footprint, bool), edge)
    if mask is not None:
        blank &= ~np.asarray(mask, bool)
    n_reg = int(regions.max()) + 1 if (regions >= 0).any() else 0
    lab, v, fl = regions[blank].astype(np.int32), z[blank], flux[blank]
    del cov, z, flux, blank                                     # from here on the blank pixels' values only
    if len(v) < 1000:
        raise ValueError(f"only {len(v)} blank pixels: too few to measure the noise")
    order = group_order(lab)                                    # grouped by region (radix sort of the labels);
    lab = lab[order]                                            # each array replaced in turn, so that one copy of
    v = v[order]                                                # the values is held at a time
    fl = fl[order]
    del order
    start = np.searchsorted(lab, np.arange(n_reg))
    stop = np.searchsorted(lab, np.arange(n_reg), side="right")
    n_blank = stop - start
    med_all, fallback = lower_half_sigma(v)
    offset_all = med_all / fallback
    factors = np.full(n_reg, fallback)
    offsets = np.full(n_reg, np.nan)
    levels = np.full(n_reg, np.nan)
    level_all = float(np.median(fl))
    measured = n_blank >= min_pixels

    def one(r: int) -> tuple[float, float, float]:              # regions are independent: in threads
        med, width = _lower_half_order(v[start[r]:stop[r]])
        f = fl[start[r]:stop[r]]
        return med, width, float(np.partition(f, len(f) // 2)[len(f) // 2])

    todo = np.nonzero(measured)[0]
    for r, (med, factors[r], levels[r]) in zip(todo, thread_map(one, todo, threads_for(len(v))), strict=True):
        offsets[r] = med / factors[r]
    neighbor = nearest_measured(regions, measured)
    fill = ~measured & (neighbor >= 0)
    factors[fill] = factors[neighbor[fill]]
    log.debug("region noise factors: %d of %d regions measured, %d blank pixels, factor of all blank pixels %.4f, "
              "offset of all blank pixels %+.4f sigma", int(measured.sum()), n_reg, len(v), fallback, offset_all)
    for r in range(n_reg):
        log.debug("  region %d: %d blank pixels, factor %.4f, offset %+.4f sigma%s", r, int(n_blank[r]), factors[r],
                  offsets[r], "" if measured[r] else f" (too few pixels: factor and level of region {neighbor[r]})")
    # The absolute offset depends on the source mask (UDS 4k F356W: -0.07 to +0.05 sigma between masks at 3 and 5
    # sigma), so only the steps between regions are checked.
    bad = np.nonzero(measured & (np.abs(offsets - offset_all) > OFFSET_LIMIT))[0]
    check(log, not len(bad),
          "background steps between exposure regions above %.2f sigma (offset of all blank pixels %+.3f; regions %s): "
          "a step of 0.1 sigma changes the false-detection rate at 5 sigma by a factor 1.7; check the background "
          "subtraction", OFFSET_LIMIT, offset_all, {int(r): round(float(offsets[r]), 3) for r in bad})
    check(log, n_blank[~measured].sum() <= 0.1 * len(v),
          "%.1f%% of the blank pixels lie in regions with fewer than %d blank pixels, which take the factor and level "
          "of their nearest measured region (expected below 10%%: regions are at least 100 arcsec^2)", 100 * n_blank[~measured].sum() / len(v),
          min_pixels)
    if measured.any():
        rel = factors[measured] / np.median(factors[measured])
        check(log, bool(np.all((rel > 1 / 1.5) & (rel < 1.5))),
              "region noise factors range %.3f-%.3f times their median (expected within a factor of 1.5: steps "
              "between exposure sets are below 40%% on UDS); regions %s", rel.min(), rel.max(),
              np.nonzero(measured)[0][(rel <= 1 / 1.5) | (rel >= 1.5)].tolist())
    return RegionNoise(factors=factors, n_blank=n_blank, measured=measured, fallback=fallback, offsets=offsets,
                       offset_all=offset_all, levels=levels, level_all=level_all, neighbor=neighbor)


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
    autocorrelation rho (pixel_autocorrelation). The explicit route, for models of the noise only (mock noise, the
    pixel/kernel split of noise maps): detection measures kappa directly as the width of the matched-filter S/N
    (matched_snr), which includes every lag, where this sum stops at the lags of rho. Closed form, no simulated noise:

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


STRIP_ROWS = 2048    # rows per strip of the local image operations below (memory: one strip at a time)


def _by_strips(fn: Callable[..., np.ndarray], arrays: Sequence[np.ndarray], margin: int, dtype: type = np.float32,
               strip_rows: int | None = None) -> np.ndarray:
    """fn(*arrays) computed in strips of rows, each read with `margin` more rows on both sides: the same result as
    fn on the whole arrays when fn looks at most `margin` rows away (a correlation with a kernel of half-height
    margin, a distance up to margin), in the memory of a few strips. Strips run in threads (onecat.parallel), each
    writing its own rows."""
    ny = np.shape(arrays[0])[0]
    strip_rows = strip_rows or STRIP_ROWS
    out = np.empty(np.shape(arrays[0]), dtype)

    def one(y0: int) -> None:
        y1 = min(ny, y0 + strip_rows)
        r0, r1 = max(0, y0 - margin), min(ny, y1 + margin)
        out[y0:y1] = fn(*(a[r0:r1] for a in arrays))[y0 - r0:y1 - r0]

    for _ in thread_map(one, range(0, ny, strip_rows), threads_for(np.shape(arrays[0]))):
        pass
    return out


def footprint_inner(footprint: np.ndarray, edge: int) -> np.ndarray:
    """Pixels of the footprint farther than `edge` px from its outer border: holes inside it (bad pixels, small gaps)
    are filled first, so they remove no area around them. The distances are computed in strips (_by_strips); a strip
    with no pixel outside the filled footprint within edge rows is inner everywhere."""
    from scipy import ndimage

    def inner(filled: np.ndarray) -> np.ndarray:
        if filled.all():                       # scipy's distance transform has no background to measure from here
            return np.ones(filled.shape, bool)
        return ndimage.distance_transform_edt(filled) > edge

    filled = ndimage.binary_fill_holes(footprint)
    return np.asarray(footprint, bool) & _by_strips(inner, [filled], edge + 1, bool)


def matched_snr(sci: np.ndarray, wht: np.ndarray, kernel: np.ndarray | None = None) -> np.ndarray:
    """S/N of one band for rms = 1 / sqrt(wht): without a kernel sci sqrt(wht); with one the matched filter
    K * (sci wht) / sqrt(K^2 * wht) (onecat.matched.band_maps: N / sqrt(W)); 0 without data (float32). In strips
    (_by_strips).

    For correlated noise its width on blank sky is kappa = sqrt(sum_d A(d) rho(d) / A(0)), A the autocorrelation of
    the kernel and rho that of the noise (constant wht): the data's autocorrelation weighted by the filter's, at every
    lag. Detection measures this width directly and never computes rho (docs/method.md, "K, kappa and the pixel
    correlation C")."""
    from onecat.matched import correlate

    k = None if kernel is None else np.asarray(kernel, np.float64)

    def snr(sci: np.ndarray, wht: np.ndarray) -> np.ndarray:
        cov = (wht > 0) & np.isfinite(wht) & np.isfinite(sci)
        w = np.where(cov, wht, 0.0).astype(np.float32)
        if k is None:
            return (np.where(cov, sci, 0.0) * np.sqrt(w)).astype(np.float32)
        n = correlate((np.where(cov, sci, 0.0) * w).astype(np.float32), k)
        var = np.maximum(correlate(w, np.square(k)), 0.0)
        return np.where(var > 0, n / np.sqrt(np.where(var > 0, var, 1.0)), 0.0).astype(np.float32)

    return _by_strips(snr, [sci, wht], 0 if k is None else k.shape[0] // 2)


def matched_flux(sci: np.ndarray, wht: np.ndarray, kernel: np.ndarray | None = None) -> np.ndarray:
    """The kernel's flux estimate at every pixel for rms = 1 / sqrt(wht), K * (sci wht) / (K * wht): the
    inverse-variance weighted local mean of the science pixels (a background level in science units); without a
    kernel the science pixels; 0 without data (float32). In strips (_by_strips)."""
    from onecat.matched import correlate

    k = None if kernel is None else np.asarray(kernel, np.float64)

    def flux(sci: np.ndarray, wht: np.ndarray) -> np.ndarray:
        cov = (wht > 0) & np.isfinite(wht) & np.isfinite(sci)
        w = np.where(cov, wht, 0.0).astype(np.float32)
        if k is None:
            return np.where(cov, sci, 0.0).astype(np.float32)
        n = correlate((np.where(cov, sci, 0.0) * w).astype(np.float32), k)
        d = correlate(w, k)
        return np.where(d > 0, n / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)

    return _by_strips(flux, [sci, wht], 0 if k is None else k.shape[0] // 2)


def background_map(nf: NoiseFactors, regions: np.ndarray | None, shape: tuple[int, int],
                   wht: np.ndarray | None = None) -> np.ndarray | None:
    """The sky of nf.region_sky to subtract from the science pixels; None without a sky (float32). Per overlap region
    (nf.region_factors set): on the pixels of `regions` (the band's region map; 0 outside every region: rasterized
    region maps cover the footprint). Per weight class (nf.thresholds not empty): on the class of every pixel's weight
    `wht`. A band without either: one sky."""
    if nf.region_sky is None:
        return None
    off = np.asarray(nf.region_sky, np.float32)
    if nf.region_factors is None:
        if not len(nf.thresholds):                               # one region or class: one sky
            return np.full(shape, off[0], np.float32)
        if wht is None or np.shape(wht) != tuple(shape):
            raise ValueError("a sky per weight class needs the band's weights on the same pixels")
        cls = np.clip(np.digitize(wht, nf.thresholds), 0, len(off) - 1)
        return np.where(wht > 0, off[cls], 0.0).astype(np.float32)
    if regions is None or np.shape(regions) != tuple(shape):
        raise ValueError("a sky per overlap region needs the band's region map on the same pixels")
    inside = (regions >= 0) & (regions < len(off))
    return np.where(inside, off[np.where(inside, regions, 0)], 0.0).astype(np.float32)


def background_corrected(sci: np.ndarray, nf: NoiseFactors, regions: np.ndarray | None,
                         wht: np.ndarray | None = None) -> np.ndarray:
    """sci minus the sky of nf (background_map); sci itself without region_sky."""
    bg = background_map(nf, regions, np.shape(sci), wht)
    return sci if bg is None else (sci - bg).astype(np.float32)


def _lower_half_order(x: np.ndarray) -> tuple[float, float]:
    """(median, sigma) from the order statistics n // 2 and int(LOWER n) of x (np.partition, O(n); the values of the
    sorted x at those positions)."""
    n = len(x)
    lo, mid = int(LOWER * n), n // 2
    p = np.partition(x, [lo, mid])
    med = float(p[mid])
    return med, med - float(p[lo])


def _negative_half_sigma(x: np.ndarray, fix_mean: bool = True) -> float:
    """Width of a Gaussian fitted to the histogram bins below +0.05 std of x (200 bins over +-6 std, std from a
    3 sigma clip), its mean fixed at 0 or free (aperpy's build_detection)."""
    _, _, std = sigma_clipped_stats(x, sigma=3.0)
    hist, edges = np.histogram(x, bins=200, range=(-6 * std, 6 * std))
    centers = 0.5 * (edges[1:] + edges[:-1])
    sel = centers < 0.05 * std
    if fix_mean:
        gauss = lambda c, a, s: a * np.exp(-0.5 * (c / s) ** 2)
        (_, s), _ = curve_fit(gauss, centers[sel], hist[sel], p0=(0.9 * hist.max(), std))
    else:
        gauss = lambda c, a, m, s: a * np.exp(-0.5 * ((c - m) / s) ** 2)
        (_, _, s), _ = curve_fit(gauss, centers[sel], hist[sel], p0=(0.9 * hist.max(), 0.0, std))
    return float(abs(s))
